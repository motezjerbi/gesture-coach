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
