"""Juge de l'AUTRE main (signes a deux mains).

Ce qu'on a : pour chaque image, le poignet et le bout de l'index de l'autre main, dans le repere
des epaules (points 24 et 25 des sequences a 26 points) ; main non vue = position de repos
OTHER_REST. Pas la forme complete de l'autre main : on juge donc OU elle est et COMMENT elle
bouge par rapport a la main principale, pas ses doigts.

Pour un geste (partie active de la main principale, comme le reste du coach), 8 instants :
  - autre poignet par rapport au poignet principal (2 valeurs) ;
  - autre poignet par rapport aux epaules (2) ;
  - direction de l'index de l'autre main depuis son poignet (2) ;
  + part des images ou l'autre main est vue.
Ecart d'un geste = moyenne des z robustes au carre (median / ecart absolu median des
references, plancher pour ne pas exploser), limites a 25 pour qu'un seul instant aberrant ne
decide pas tout. p-valeur conforme : comparaison aux ecarts des references, chacune jugee sans
elle (meme regle que reliability.ReliableCoach).
"""
import numpy as np
from src.preprocessing import OTHER_REST
from src.reliability import conformal_p

K = 8                       # instants compares
MIN_SEEN = 0.5              # signe a deux mains : autre main vue plus de la moitie du temps (mediane des refs)
FAUTE, INCERTAIN = 0.05, 0.20


def _span(seq):
    from src.recognizer import trim
    return trim(seq)


def seen_mask(seq):
    return np.abs(seq[:, 24, :2] - np.array(OTHER_REST)).sum(1) > 1e-6


def other_features(seq):
    """seq (T, 26, 3) -> vecteur (6 K + 1)."""
    s = _span(np.asarray(seq, np.float32))
    seen = seen_mask(s)
    dom, ow, oi = s[:, 21, :2], s[:, 24, :2], s[:, 25, :2]
    d = oi - ow
    d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6)
    d[~seen] = 0
    f = np.concatenate([ow - dom, ow, d], 1)
    t = np.linspace(0, len(f) - 1, K)
    g = np.stack([np.interp(t, np.arange(len(f)), f[:, j]) for j in range(f.shape[1])], 1)
    return np.concatenate([g.ravel(), [seen.mean()]]).astype(np.float32)


class OtherHandJudge:
    def __init__(self, floor=0.05):
        self.floor = floor

    def fit(self, refs):
        """refs : sequences (T, 26, 3) des natifs (signeurs webcam train/val)."""
        F = np.stack([other_features(r) for r in refs])
        self.seen = float(np.median(F[:, -1]))
        self.active = self.seen > MIN_SEEN
        self.F = F
        self.med, self.mad = self._stats(F)
        # chaque reference jugee par des statistiques calculees sans elle
        self.cal = np.array([self._score(F[i], *self._stats(np.delete(F, i, 0))) for i in range(len(F))])
        return self

    def _stats(self, F):
        med = np.median(F, 0)
        mad = 1.4826 * np.median(np.abs(F - med), 0)
        return med, np.maximum(mad, self.floor)

    @staticmethod
    def _score(f, med, mad):
        z = (f - med) / mad
        return float(np.mean(np.minimum(z ** 2, 25)))

    def judge(self, seq):
        """-> dict(statut, p, conseils) ; statut 'non_jugee' si le signe se fait a une main."""
        if not self.active:
            return dict(statut="non_jugee", p=None, conseils=[])
        f = other_features(seq)
        p = conformal_p(self._score(f, self.med, self.mad), self.cal)
        statut = "faute" if p <= FAUTE else "incertain" if p <= INCERTAIN else "conforme"
        return dict(statut=statut, p=p, conseils=self._tips(f) if statut != "conforme" else [])

    def _tips(self, f):
        tips = []
        if f[-1] < self.seen - 0.4:
            tips.append(f"autre main peu visible ({100 * f[-1]:.0f} % des images, natifs {100 * self.seen:.0f} %) : "
                        "elle participe a ce signe")
            return tips
        g = f[:-1].reshape(K, 6); m = self.med[:-1].reshape(K, 6)
        dx, dy = (g[:, 0:2] - m[:, 0:2]).mean(0)          # autre poignet / poignet principal
        if np.hypot(dx, dy) > 0.25:
            where = ("plus bas" if dy > 0 else "plus haut") if abs(dy) >= abs(dx) else "plus a l'exterieur ou a l'interieur"
            tips.append(f"autre main mal placee par rapport a la main principale ({where}, ecart {np.hypot(dx, dy):.2f} largeur d'epaules)")
        mv, mm = np.ptp(g[:, 2:4], 0).sum(), np.ptp(m[:, 2:4], 0).sum()
        if mm > 0.3 and mv < 0.4 * mm:
            tips.append("autre main trop immobile : chez les natifs elle bouge pendant ce signe")
        return tips


# ---------------------------------------------------------------------------------------------
# Version 2 : trois familles jugees separement (mesure v1 chez Lolo : un seul ecart global sur 49
# valeurs diluait les fautes ; absente detectee 63 %, deplacee 0,25 : 23 %, immobile : 15 %,
# soit le niveau des fausses alertes).
#   presence : part des images ou l'autre main est vue ;
#   position : position moyenne de l'autre poignet (par rapport au poignet principal et aux epaules) ;
#   mouvement : chemin parcouru par l'autre poignet (seulement si les natifs la bougent).
# Chaque famille donne une p-valeur conforme ; le geste garde la plus petite, elle-meme comparee a
# celle des references (chacune jugee sans elle) : la garantie de fausse alerte est conservee.
# ---------------------------------------------------------------------------------------------
MOVE_MIN = 0.3              # chemin median des natifs (largeurs d'epaules) pour juger le mouvement


def family_values(seq):
    s = _span(np.asarray(seq, np.float32))
    seen = seen_mask(s)
    if seen.sum() >= 2:
        ow, dom = s[seen, 24, :2], s[seen, 21, :2]
        pos = np.concatenate([(ow - dom).mean(0), ow.mean(0)])
        path = float(np.linalg.norm(np.diff(ow, axis=0), axis=1).sum())
    else:
        pos = np.array([*(np.array(OTHER_REST) - s[:, 21, :2].mean(0)), *OTHER_REST], np.float32)
        path = 0.0
    return float(seen.mean()), pos.astype(np.float32), path


class OtherHandJudge2:
    def __init__(self, floor=0.05):
        self.floor = floor

    def fit(self, refs):
        V = [family_values(r) for r in refs]
        self.S = np.array([v[0] for v in V]); self.P = np.stack([v[1] for v in V]); self.M = np.array([v[2] for v in V])
        self.seen = float(np.median(self.S))
        self.active = self.seen > MIN_SEEN
        self.moves = float(np.median(self.M)) > MOVE_MIN
        n = len(V)
        loo = [self._scores(i) for i in range(n)]               # scores de chaque ref, stats sans elle
        self.fam_cal = {k: np.array([l[k] for l in loo]) for k in loo[0]}
        self.minp_cal = np.array([min(conformal_p(loo[i][k], np.delete(self.fam_cal[k], i)) for k in loo[i])
                                  for i in range(n)])
        return self

    def _stats(self, idx):
        P = self.P[idx]
        med = np.median(P, 0)
        return med, np.maximum(1.4826 * np.median(np.abs(P - med), 0), self.floor)

    def _scores(self, i=None, vals=None):
        idx = np.arange(len(self.S)) if i is None else np.delete(np.arange(len(self.S)), i)
        seen, pos, path = vals if vals is not None else (self.S[i], self.P[i], self.M[i])
        med, mad = self._stats(idx)
        out = {"presence": -seen, "position": float(np.sum(np.minimum(((pos - med) / mad) ** 2, 100)))}
        if self.moves:
            out["mouvement"] = -np.log(path + 0.02)
        return out

    def judge(self, seq):
        if not self.active:
            return dict(statut="non_jugee", p=None, conseils=[], familles={})
        vals = family_values(seq)
        sc = self._scores(vals=vals)
        # meme resolution que les references (chacune comparee a n - 1 autres) : sinon un geste
        # pourrait obtenir une p-valeur plus petite que toutes les leurs, par simple arrondi
        fam = {k: float(np.mean([conformal_p(v, np.delete(self.fam_cal[k], j)) for j in range(len(self.fam_cal[k]))]))
               for k, v in sc.items()}
        p = conformal_p(-min(fam.values()), -self.minp_cal)
        floor = 1.0 / (len(self.minp_cal) + 1) + 1e-9         # plus petite p possible (voir reliability)
        statut = "faute" if p <= max(FAUTE, floor) else "incertain" if p <= INCERTAIN else "conforme"
        return dict(statut=statut, p=p, familles=fam,
                    conseils=self._tips(vals, fam) if statut != "conforme" else [])

    def _tips(self, vals, fam):
        seen, pos, path = vals
        k = min(fam, key=fam.get)
        if k == "presence":
            return [f"autre main peu visible ({100 * seen:.0f} % des images, natifs {100 * self.seen:.0f} %) : "
                    "elle participe à ce signe"]
        if k == "position":
            d = pos[:2] - np.median(self.P[:, :2], 0)
            where = ("plus basse" if d[1] > 0 else "plus haute") if abs(d[1]) >= abs(d[0]) else "trop écartée ou trop rapprochée"
            return [f"autre main mal placée par rapport à la main principale ({where}, "
                    f"écart {np.hypot(*d):.2f} largeur d'épaules)"]
        return [f"autre main trop immobile (chemin {path:.2f}, natifs {np.median(self.M):.2f} largeur d'épaules)"]
