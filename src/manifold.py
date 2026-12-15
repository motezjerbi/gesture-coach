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
from src.compare import align, open_end_coverage
from src.features import hand_features, FEATURE_NAMES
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

    def __init__(self, dba_iters=3, trim=True):
        self.dba_iters = dba_iters
        self.trim = trim            # decoupe la partie active (debut/fin immobiles retires)

    def _prep(self, seq):
        """Normalisation + decoupage : si la video est beaucoup plus longue qu'un geste normal
        (signe repete, video longue), on ne garde que la fenetre qui ressemble le plus au
        geste type (fenetres de 0,75 a 1,5 fois la duree mediane, comparees par DTW)."""
        s = canonical(seq)
        if not self.trim or getattr(self, "mu", None) is None or len(s) <= 2 * self.median_len:
            return s
        f = self._feat(s)
        best, span = np.inf, (0, len(s))
        for w in {int(round(r * self.median_len)) for r in (0.75, 1.0, 1.25, 1.5)}:
            for a in range(0, len(s) - w + 1, 2):
                d, _ = align(_z_cost(f[a:a + w], self.mu, self.sd))
                if d < best:
                    best, span = d, (a, a + w)
        return s[span[0]:span[1]]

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
                "amplitude": "amplitude du mouvement differente de la normale"}
        tips += [f"{msgs[k]} ({cz[k]:.1f} sigma)" for k in msgs if cz[k] > 2]
        return tips
