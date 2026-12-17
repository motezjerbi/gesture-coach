"""Scoreur v2 : la 'zone normale' d'un signe (premier manifold expert, sans apprentissage profond).

Etapes de fit sur les gestes de reference :
  1. chaque geste devient une suite d'angles (src/features.py) ;
  2. on construit un PROTOTYPE par moyenne alignee (DBA : DTW Barycenter Averaging),
     au lieu de choisir un seul expert ;
  3. a chaque instant du prototype et pour chaque angle, on mesure la moyenne mu et
     la variabilite sigma entre signeurs : c'est la 'bande normale'.

Un nouveau geste est juge sur 5 composantes, chacune comparee a ce que font les references :
  - forme      : ecart aux angles normaux, en nombre de sigma (DTW 'Mahalanobis') ;
  - faute_locale : l'angle le plus hors-norme (un seul doigt mal place ressort) ;
  - rythme     : plus long arret au milieu du geste (hesitation), relatif a sa propre vitesse,
                 donc insensible a un geste globalement plus lent ou plus rapide ;
  - completude : part du prototype que le geste ne couvre pas (fin libre, puis debut libre
                 en retournant le temps) ;
  - amplitude  : ampleur du mouvement par rapport aux references.
"""
import numpy as np
from src.compare import align, open_end_coverage, best_window
from src.features import hand_features, FEATURE_NAMES, active_span
from src.scorers import Scorer, canonical
from src.degradations import _resample

COMPONENTS = ["forme", "faute_locale", "rythme", "completude", "amplitude"]
# echelle minimale de chaque composante (evite de diviser par ~0 si les references sont tres regulieres)
MIN_SCALE = np.array([0.05, 0.1, 0.03, 0.03, 0.05])


def _euclid_cost(a, b):
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).mean(-1))


def _z_cost(x, mu, sd):
    return (((x[:, None, :] - mu[None]) / sd[None]) ** 2).mean(-1)


def _project(x, proto, cost_fn):
    """Aligne x sur le prototype et renvoie x ramene sur la ligne de temps du prototype (m, F)."""
    _, path = cost_fn(x, proto)
    i, j = np.array(path).T
    out = np.zeros_like(proto)
    np.add.at(out, j, x[i])
    return out / np.bincount(j, minlength=len(proto))[:, None]


def _smooth(a, w=5):
    k = np.ones(w) / w
    pad = np.pad(a, ((w // 2, w // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, f], k, "valid") for f in range(a.shape[1])], 1)


def _softplus(z):
    return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0)


class ManifoldScorer(Scorer):
    name = "zone_normale_v2"
    WINDOW_RATIOS = (0.75, 1.0, 1.25, 1.5)     # tailles de fenetre essayees (x duree mediane)
    WINDOW_ABOVE = 2.0                          # on ne cherche une fenetre qu'au-dela de 2x la duree type
    WINDOW_METHOD = "fenetres"                  # ou "sous_sequence" : passage qui couvre tout le prototype
    WINDOW_TOL = 0.2                            # parmi les fenetres a +20 % du meilleur cout : la plus longue
                                                # (sinon la plus courte gagne : un seul demi-mouvement juge)

    def __init__(self, dba_iters=3, trim=True):
        self.dba_iters = dba_iters
        self.trim = trim            # decoupe la partie active (debut/fin immobiles retires)

    def _prep(self, seq):
        """Normalisation + decoupage : si la video est beaucoup plus longue qu'un geste normal
        (signe repete, video longue), on ne garde que la fenetre qui ressemble le plus au
        geste type (fenetres de 0,75 a 1,5 fois la duree mediane, comparees par DTW)."""
        s = canonical(seq)
        a, b = self.window(s)
        return s[a:b]

    def window(self, s):
        """(debut, fin) de la partie gardee pour juger (toute la sequence si elle est courte)."""
        if not self.trim or getattr(self, "mu", None) is None or len(s) <= 1.5 * self.median_len:
            return 0, len(s)
        # 1) main immobile avant / apres le signe (video perso : on se prepare, on attend) : retiree
        a0, b0 = active_span(s, min_len=max(6, int(0.75 * self.median_len)))
        if b0 - a0 <= self.WINDOW_ABOVE * self.median_len:
            return a0, b0
        # 2) encore trop long (signe repete...) : fenetre la plus proche du geste type
        f = self._feat(s[a0:b0])
        if self.WINDOW_METHOD == "sous_sequence":
            # DTW sous-sequence : le prototype est parcouru EN ENTIER, debut et fin libres dans
            # la video -> le passage garde contient tout le geste type, a sa propre vitesse
            a, b = best_window(_z_cost(f, self.mu, self.sd).T)
            need = int(round(0.5 * self.median_len))
            if b - a < need:
                c = (a + b) // 2
                a = max(0, min(c - need // 2, len(f) - need)); b = a + need
            return a0 + a, a0 + b
        cands = []
        for w in {int(round(r * self.median_len)) for r in self.WINDOW_RATIOS}:
            for a in range(0, b0 - a0 - w + 1, 2):
                cands.append((align(_z_cost(f[a:a + w], self.mu, self.sd))[0], a, a + w))
        if not cands:
            return a0, b0
        best = min(c[0] for c in cands)
        _, a, b = max((c for c in cands if c[0] <= best * (1 + self.WINDOW_TOL)), key=lambda c: (c[2] - c[1], -c[0]))
        return a0 + a, a0 + b

    def passages(self, s, length=1.25, stride=0.5):
        """Pour juger TOUT le geste : la partie active (pauses retirees) decoupee en passages de
        `length` x la duree type, qui se chevauchent (pas de `stride` x leur longueur) et couvrent
        tout, du premier au dernier image. Une seule passage si le geste est court."""
        n = len(s)
        if not self.trim or getattr(self, "mu", None) is None or n <= 1.5 * self.median_len:
            return [(0, n)]
        a0, b0 = active_span(s, min_len=max(6, int(0.75 * self.median_len)))
        if b0 - a0 <= self.WINDOW_ABOVE * self.median_len:
            return [(a0, b0)]
        w = int(round(length * self.median_len))
        step = max(1, int(round(stride * w)))
        starts = list(range(a0, b0 - w + 1, step))
        if starts[-1] + w < b0:
            starts.append(b0 - w)
        return [(a, a + w) for a in starts]

    def can_judge(self, seq, min_frac=0.3, min_frames=6):
        """Garde-fou : refuse de noter un geste trop court pour etre juge (detection ratee,
        video coupee). Retourne (ok, raison)."""
        seq = self._prep(seq)
        need = max(min_frames, int(min_frac * self.median_len))
        if len(seq) < need:
            return False, f"sequence trop courte : {len(seq)} images, il en faut au moins {need}"
        if len(seq) > 3 * self.median_len:
            return False, (f"sequence trop longue : {len(seq)} images pour un geste de ~{self.median_len:.0f} ; "
                           "coupez la video autour du signe")
        return True, ""

    def _feat(self, seq):
        """Angles du geste, avec la flexion orientee : positif = plie vers la paume."""
        f = hand_features(seq)
        f[:, :15] *= self.flex_sign
        return f

    def _fit(self):
        self.mu = None
        if self.trim:
            self.refs = {k: self._prep(v) for k, v in self.refs.items()}
        self.median_len = float(np.median([len(v) for v in self.refs.values()]))
        # references aberrantes ecartees : trop courtes (detection ratee) ou beaucoup trop
        # longues (main restee visible avant/apres le signe). Sur les donnees reelles, certains
        # 'gestes' font 190 images pour une mediane de 20 : ils deformaient tout le prototype.
        lo, hi = 0.3 * self.median_len, 3 * self.median_len
        n0 = len(self.refs)
        self.refs = {k: v for k, v in self.refs.items() if lo <= len(v) <= hi}
        self.n_excluded = n0 - len(self.refs)
        raw = [hand_features(v) for v in self.refs.values()]
        # les doigts sont en moyenne un peu plies vers la paume : cela fixe le signe
        self.flex_sign = 1.0 if np.median(np.concatenate([r[:, :15] for r in raw])) >= 0 else -1.0
        feats = [self._feat(v) for v in self.refs.values()]
        K = len(feats)
        M = np.zeros((K, K))
        for a in range(K):
            for b in range(a + 1, K):
                M[a, b] = M[b, a] = align(_euclid_cost(feats[a], feats[b]))[0]
        # medoide choisi parmi les gestes de duree proche de la mediane : la DTW 'moyenne le long
        # du chemin' favorise sinon les sequences tres longues, et le prototype en herite
        lens = np.array([len(f) for f in feats])
        ok = (lens >= 0.67 * self.median_len) & (lens <= 1.5 * self.median_len)
        cand = np.where(ok)[0] if ok.any() else np.arange(K)
        proto = feats[int(cand[M[np.ix_(cand, cand)].sum(1).argmin()])].astype(np.float64)
        euclid = lambda x, p: align(_euclid_cost(x, p))
        for _ in range(self.dba_iters):
            A = np.stack([_project(f, proto, euclid) for f in feats])
            proto = A.mean(0)
        self._A, self._feats = A, feats
        self.mu, self.sd = self._band(A)
        self.amp_ref = np.median([self._amp(f) for f in feats])

    def _band(self, A):
        mu = A.mean(0)
        sd = _smooth(A.std(0))
        floor = np.maximum(0.5 * np.median(sd, 0), 0.02)
        return mu, np.maximum(sd, floor)

    @staticmethod
    def _amp(f):
        return f.std(0).sum()

    @staticmethod
    def _longest_pause(f, margin=0.15, still=0.15):
        """Plus longue suite d'images quasi immobiles, hors debut et fin (fraction de la duree)."""
        v = np.linalg.norm(np.diff(f, axis=0), axis=1)
        a, b = int(margin * len(v)), int((1 - margin) * len(v))
        if b - a < 3:
            return 0.0
        moving = np.median(v) + 1e-9
        quiet = v[a:b] < still * moving
        best = run = 0
        for q in quiet:
            run = run + 1 if q else 0
            best = max(best, run)
        return best / len(f)

    # ---- les composantes ----
    def _components(self, f, mu, sd, amp_ref):
        d, path = align(_z_cost(f, mu, sd))
        # faute locale : l'angle le plus hors-norme (ecart RMS dans le temps). La 'forme' fait la
        # moyenne sur les 21 angles et dilue un seul doigt mal place ; ici, il ressort.
        i, j = np.array(path).T
        local = np.sqrt((((f[i] - mu[j]) / sd[j]) ** 2).mean(0)).max()
        # quelle part du prototype le geste couvre-t-il ? (DTW a fin libre, puis a debut libre)
        cost = _z_cost(f, mu, sd)
        skipped = (1 - open_end_coverage(cost)) + (1 - open_end_coverage(cost[::-1, ::-1]))
        return np.array([np.sqrt(d),                                  # forme (sigma RMS)
                         local,                                       # faute locale (pire angle)
                         self._longest_pause(f),                      # rythme
                         skipped,                                     # completude (part sautee)
                         abs(np.log(self._amp(f) / amp_ref))])        # amplitude

    def _train_badness(self):
        # chaque reference est jugee par une bande construite SANS elle (leave-one-out)
        K = len(self._feats)
        comps = []
        for k, f in enumerate(self._feats):
            A_k = self._A[np.arange(K) != k]
            mu, sd = self._band(A_k)
            amp = np.median([self._amp(g) for g in self._feats if g is not f])
            comps.append(self._components(f, mu, sd, amp))
        comps = np.array(comps)
        self.center = np.median(comps, 0)
        self.scale = np.maximum(comps.std(0), MIN_SCALE)
        self.ref_components = comps
        return [self._combine(c) for c in comps]

    def _combine(self, c):
        z = (c - self.center) / self.scale
        return float(_softplus(z).sum())

    def components_z(self, seq):
        c = self._components(self._feat(self._prep(seq)), self.mu, self.sd, self.amp_ref)
        return dict(zip(COMPONENTS, (c - self.center) / self.scale))

    def badness(self, seq):
        return self._combine(self._components(self._feat(self._prep(seq)), self.mu, self.sd, self.amp_ref))

    # ---- feedback explicable ----
    def explain(self, seq, top=3):
        """Conseils : quels angles sortent de la bande normale, quand et dans quel sens."""
        f = self._feat(self._prep(seq))
        _, path = align(_z_cost(f, self.mu, self.sd))
        i, j = np.array(path).T
        z = (f[i] - self.mu[j]) / self.sd[j]
        phase = np.minimum(j * 3 // len(self.mu), 2)
        rows = []
        for p, pname in enumerate(["debut", "milieu", "fin"]):
            m = phase == p
            if m.any():
                zm = z[m].mean(0)
                rows += [(abs(zm[k]), FEATURE_NAMES[k], pname, zm[k]) for k in range(len(zm))]
        rows.sort(reverse=True)
        tips = []
        for _, name, pname, zk in rows[:top]:
            if "flexion" in name:
                sens = "trop plie" if zk > 0 else "pas assez plie"
            elif "ecart" in name:
                sens = "doigts trop ecartes" if zk > 0 else "doigts trop serres"
            elif name == "emplacement horizontal":
                sens = "main trop vers l'exterieur" if zk > 0 else "main trop vers le centre du corps"
            elif name == "emplacement vertical":
                sens = "main trop basse" if zk > 0 else "main trop haute"
            elif "rotation" in name:
                sens = "main trop tournee d'un cote" if zk > 0 else "main trop tournee de l'autre cote"
            else:
                sens = "trop incline vers la camera" if zk > 0 else "pas assez incline"
            tips.append(f"{name} : {sens} en {pname} de geste ({abs(zk):.1f} sigma)")
        cz = self.components_z(seq)
        msgs = {"rythme": "hesitation : arret au milieu du geste",
                "completude": "geste incomplet (une partie du mouvement manque)",
                "amplitude": ("mouvement plus ample que chez les natifs" if self._amp(f) > self.amp_ref
                              else "mouvement moins ample que chez les natifs")}
        tips += [f"{msgs[k]} ({cz[k]:.1f} sigma)" for k in msgs if cz[k] > 2]
        return tips


# ---------------------------------------------------------------------------------------------
# v3 : precision des doigts
# ---------------------------------------------------------------------------------------------
FINGER_LABELS = ["pouce", "index", "majeur", "annulaire", "auriculaire"]


def finger_curls(f):
    """Courbure totale de chaque doigt (somme de ses 3 flexions) : (..., F) -> (..., 5).

    Plier un doigt fait bouger ses 3 articulations dans le meme sens ; MediaPipe, lui,
    repartit souvent mal la flexion entre les articulations. La somme est donc plus stable
    entre signeurs que chaque articulation (majeur : 30 deg au lieu de 37, auriculaire 35 au lieu de 46)."""
    return f[..., :15].reshape(*f.shape[:-1], 5, 3).sum(-1)


class FingerManifoldScorer(ManifoldScorer):
    """Zone normale v3 : la 'faute locale' est jugee doigt par doigt, chacun a sa propre echelle.

    Probleme mesure (v2) : la faute locale prenait l'angle le plus hors-norme, en nombre de sigma.
    Mais certains angles (bout des doigts, majeur...) sont naturellement tres variables : chez
    un natif, l'un d'eux est presque toujours le 'pire', et un index plie de 45 deg ne depasse
    pas ce bruit de fond.
    v3 : (1) on ajoute la courbure totale de chaque doigt ; (2) chaque ecart (24 angles + 5
    courbures) est compare a la distribution du MEME ecart chez les natifs (leave-one-out),
    puis on prend le pire. Un doigt ne ressort que s'il est inhabituel POUR CE DOIGT.
    Ne modifie que la composante 'faute_locale' ; le reste est identique a v2.
    """
    name = "zone_normale_v3"

    def _fit(self):
        super()._fit()
        self.mu_c, self.sd_c = self._band(finger_curls(self._A))

    def _local_vector(self, f, mu, sd, mu_c, sd_c, path):
        """Ecart RMS (en sigma, le long de l'alignement) de chaque angle puis de chaque doigt."""
        i, j = np.array(path).T
        r = np.sqrt((((f[i] - mu[j]) / sd[j]) ** 2).mean(0))
        fc = finger_curls(f)
        rc = np.sqrt((((fc[i] - mu_c[j]) / sd_c[j]) ** 2).mean(0))
        return np.concatenate([r, rc])

    def _components(self, f, mu, sd, amp_ref, mu_c=None, sd_c=None):
        mu_c = self.mu_c if mu_c is None else mu_c
        sd_c = self.sd_c if sd_c is None else sd_c
        c = super()._components(f, mu, sd, amp_ref)
        _, path = align(_z_cost(f, mu, sd))
        v = self._local_vector(f, mu, sd, mu_c, sd_c, path)
        self._last_local = v
        if getattr(self, "loc_center", None) is not None:
            c[1] = ((v - self.loc_center) / self.loc_scale).max()
        return c

    def _train_badness(self):
        K = len(self._feats)
        self.loc_center = None
        bands = []
        for k, f in enumerate(self._feats):                       # leave-one-out
            A_k = self._A[np.arange(K) != k]
            mu, sd = self._band(A_k)
            mu_c, sd_c = self._band(finger_curls(A_k))
            amp = np.median([self._amp(g) for g in self._feats if g is not f])
            bands.append((f, mu, sd, amp, mu_c, sd_c))
        vecs = []
        for b in bands:                                            # 1) echelle propre a chaque ecart
            self._components(*b)
            vecs.append(self._last_local)
        vecs = np.array(vecs)
        self.loc_center = np.median(vecs, 0)
        self.loc_scale = np.maximum(vecs.std(0), 0.1)
        comps = np.array([self._components(*b) for b in bands])    # 2) composantes finales
        self.center = np.median(comps, 0)
        self.scale = np.maximum(comps.std(0), MIN_SCALE)
        self.ref_components = comps
        return [self._combine(c) for c in comps]

    def finger_report(self, seq):
        """Pour chaque doigt : (ecart inhabituel en sigma, sens). Sens > 0 = trop plie."""
        f = self._feat(self._prep(seq))
        _, path = align(_z_cost(f, self.mu, self.sd))
        v = self._local_vector(f, self.mu, self.sd, self.mu_c, self.sd_c, path)
        z = ((v - self.loc_center) / self.loc_scale)[-5:]
        i, j = np.array(path).T
        sens = ((finger_curls(f)[i] - self.mu_c[j]) / self.sd_c[j]).mean(0)
        return {n: (float(z[k]), float(sens[k])) for k, n in enumerate(FINGER_LABELS)}

    def explain(self, seq, top=3):
        tips = super().explain(seq, top)
        for name, (z, sens) in sorted(self.finger_report(seq).items(), key=lambda t: -t[1][0]):
            if z > 2:
                tips.insert(0, f"{name} : {'trop plie' if sens > 0 else 'pas assez plie'} sur l'ensemble "
                               f"du geste (inhabituel pour ce doigt : {z:.1f} sigma)")
        return tips
