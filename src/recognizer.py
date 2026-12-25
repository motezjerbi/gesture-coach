"""Reconnaissance automatique du signe : quel signe la personne fait-elle ?

Pourquoi un modele a part ? Le coach (zone normale par signe) est fait pour juger UN signe :
compare a toutes les zones normales, il ne retrouve le bon signe que 30 % du temps (mesure sur
21 signes), car certaines zones tres larges (« hear ») attirent tous les gestes. Ici, un petit
reseau est entraine a DISTINGUER les signes entre eux (85 % de bon signe, 94 % dans le top 3 sur 21 signes).

Entree : les angles de la main + l'emplacement du poignet (src/features.py), ramenes a 32
instants. Reseau : 3 convolutions temporelles + moyenne et maximum dans le temps (~50 000
parametres, entraine en quelques minutes sur CPU). Augmentations : vitesse, camera penchee, bruit,
debut/fin coupes, et format 'video perso' (ralenti, repete, pauses), pour reconnaitre aussi
les longues videos.
"""
import pathlib
import numpy as np
import torch
import torch.nn as nn

from src.features import hand_features, active_span
from src import degradations as dg
from src.preprocessing import OTHER_REST

T = 32
# signes qui se font de la meme facon en ASL (deux mots, un seul geste) : la reconnaissance
# ne peut pas les distinguer, ils sont appris comme un seul signe (nom du premier).
SYNONYMS = {"kitty": "cat"}


class SignNet(nn.Module):
    def __init__(self, n_in, n_classes, width=1.0):
        super().__init__()
        a, b, c = (int(round(k * width)) for k in (64, 96, 128))
        self.conv = nn.Sequential(
            nn.Conv1d(n_in, a, 5, padding=2), nn.GELU(), nn.Dropout(0.2),
            nn.Conv1d(a, b, 5, padding=2), nn.GELU(), nn.Dropout(0.2),
            nn.Conv1d(b, c, 3, padding=1), nn.GELU())
        self.head = nn.Linear(2 * c, n_classes)

    def forward(self, x):                      # x : (B, T, F)
        h = self.conv(x.transpose(1, 2))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1))


class Ensemble(nn.Module):
    """Plusieurs SignNet entraines avec des tirages differents ; on moyenne leurs probabilites.
    Renvoie log(moyenne des probas) : un softmax dessus redonne exactement la moyenne."""
    def __init__(self, nets):
        super().__init__()
        self.nets = nn.ModuleList(nets)

    def forward(self, x):
        p = torch.stack([torch.softmax(n(x), 1) for n in self.nets]).mean(0)
        return torch.log(p.clamp_min(1e-8))


def _fixed(f):
    t = np.linspace(0, len(f) - 1, T)
    return np.stack([np.interp(t, np.arange(len(f)), f[:, j]) for j in range(f.shape[1])], 1).astype(np.float32)


def trim(seq, min_len=6):
    """Retire la main immobile avant et apres le signe (comme le coach)."""
    if len(seq) <= 30:
        return seq
    a, b = active_span(seq, min_len=min_len)
    return seq[a:b]


def _from_rest(f, rng, n_loc):
    """Video perso : la main monte depuis le repos (plus bas) avant le signe et/ou y redescend
    apres, ce que les clips des natifs ne montrent presque pas. On ajoute ces trajets : la main
    garde sa forme, tous les emplacements verticaux (poignet / epaules, pouce et index / bouche)
    descendent d'autant (la bouche et les epaules ne bougent pas)."""
    n = len(f)
    ys = list(range(f.shape[1] - n_loc + 1, f.shape[1], 2))
    parts = []
    for end, keep in ((f[0], rng.random() < 0.7), (f[-1], rng.random() < 0.7)):
        if not keep:
            parts.append(None); continue
        k = max(3, int(rng.uniform(0.3, 1.0) * n))
        rest = end.copy(); rest[ys] += rng.uniform(0.6, 1.5)
        w = np.linspace(0, 1, k)[:, None]
        parts.append(rest * (1 - w) + end * w)
    a, b = parts
    out = [x for x in (a, f, None if b is None else b[::-1]) if x is not None]
    return np.concatenate(out).astype(f.dtype)


# Deux mains (26 points : + poignet et index de l'autre main, les 4 dernieres colonnes) : les clips
# Kaggle ne montrent presque jamais l'autre main, les videos webcam souvent. Pour que le modele
# n'apprenne pas « autre main visible = video webcam » (et reste juste quand l'autre main n'est pas
# detectee), on la cache (position de repos) dans 30 % des exemples d'entrainement.
HIDE_OTHER = 0.3


def _style(f, rng, n_loc, sd):
    """« Autre signeur » : decalages CONSTANTS sur toute la video (le bruit image par image ne
    les imite pas). Diagnostic chez Lolo : des signes appris a 100 % sur leurs ~18 signeurs
    d'entrainement et rates chez les signeurs de test ; chaque personne a sa facon (doigts un peu
    plus ou moins plies, main un peu plus haute, gestes plus amples).
    sd : ecart-type, entre videos d'un MEME signe, de la moyenne de chaque caracteristique
    (donnees d'entrainement, moyenne sur les signes) ; le decalage tire en vaut STYLE."""
    f = f.copy()
    f += (rng.normal(0, 1, f.shape[1]) * STYLE * sd).astype(f.dtype)        # flexions, position propres au signeur
    if n_loc:
        end = f.shape[1] - (4 if n_loc >= 10 else 0)                         # autre main exclue (repos exact)
        f[:, end - (n_loc - (4 if n_loc >= 10 else 0)):end] *= np.float32(rng.uniform(0.85, 1.15))   # amplitude, taille du corps
    return f


STYLE = 0.5                 # decalage « signeur » : moitie de la variation naturelle entre videos
MIX_SAME = 0.3              # part des exemples melanges avec une autre video du meme signe


def _augment(f, rng, n_loc, style=None):
    """Augmentations appliquees directement aux caracteristiques (angles + emplacement), deja
    calculees une fois pour toutes : bien plus rapide que de refaire les angles a chaque epoque.
    - format video perso (30 %) : geste fait 1 a 3 fois (aller, retour...) et ralenti, comme
      reliability.long_version (les pauses du debut et de la fin sont retirees par trim) ;
    - sinon vitesse 0,7-1,4 ;
    - camera penchee : les angles de la main n'en dependent pas, seuls les emplacements
      (les n_loc dernieres colonnes, par paires x, y) tournent ;
    - autre main cachee (si suivie, voir HIDE_OTHER) ;
    - bruit de mesure ; debut et fin coupes de 0 a 15 %."""
    if rng.random() < 0.3:
        reps = [f if r % 2 == 0 else f[::-1] for r in range(int(rng.integers(1, 4)))]
        f = dg._resample(np.concatenate(reps), sum(map(len, reps)) / float(rng.uniform(0.35, 0.9)))
    else:
        f = dg._resample(f, len(f) / float(rng.uniform(0.7, 1.4)))
    f = f.copy()
    if style is not None and rng.random() < 0.5:
        f = _style(f, rng, n_loc, style)
    if n_loc and rng.random() < 0.4:
        f = _from_rest(f, rng, n_loc)
    if n_loc and rng.random() < 0.5:
        t = np.radians(rng.uniform(-15, 15)); c, s_ = np.cos(t), np.sin(t)
        for j in range(f.shape[1] - n_loc, f.shape[1], 2):
            x, y = f[:, j].copy(), f[:, j + 1].copy()
            f[:, j], f[:, j + 1] = c * x - s_ * y, s_ * x + c * y
    if n_loc >= 10 and rng.random() < HIDE_OTHER:
        f[:, -4:] = OTHER_REST * 2          # autre main cachee (voir HIDE_OTHER)
    if rng.random() < 0.5:
        f += rng.normal(0, 0.03, f.shape).astype(f.dtype) * f.std(0, keepdims=True)
    n = len(f)
    a, b = int(rng.uniform(0, 0.15) * n), n - int(rng.uniform(0, 0.15) * n)
    return f[a:max(b, a + 6)]


N_HAND = 22          # angles de la main ; ensuite viennent les emplacements (poignet, puis pouce et index / bouche)


def _finish(f, motion):
    """32 instants ; avec motion : + direction et vitesse du poignet (derivee de son emplacement,
    calculee APRES la mise a 32 instants, donc independante de la vitesse d'execution globale)."""
    x = _fixed(f)
    if motion:
        x = np.concatenate([x, np.gradient(x[:, N_HAND:N_HAND + 2], axis=0) * T / 4], 1)
    return x


class Recognizer:
    motion = False

    def __init__(self, signs, mu, sd, net):
        self.signs, self.mu, self.sd, self.net = list(signs), mu, sd, net

    def _x(self, f):
        return (_finish(f, self.motion) - self.mu) / self.sd

    @property
    def n_points(self):
        """Nombre de points attendus : 22 (main + poignet), 24 (+ pouce et index / bouche) ou
        26 (+ poignet et index de l'autre main)."""
        n = len(self.mu) - (2 if self.motion else 0) - N_HAND
        return 21 + n // 2

    VIEWS = ((0, 1), (0.1, 0.9), (0, 0.85), (0.15, 1))

    def proba(self, seq, views=VIEWS):
        """Probabilite de chaque signe pour une sequence (T, 22, 3). -> dict signe -> proba.
        Plusieurs lectures de la video (entiere, debut ou fin un peu coupes) : moyenne des
        probabilites, moins sensible a une preparation ou une fin mal decoupees."""
        self.net.eval()
        f = hand_features(trim(seq[:, :self.n_points]))
        n = len(f)
        X = [self._x(f[int(a * n):max(int(b * n), int(a * n) + 6)]) for a, b in views]
        with torch.no_grad():
            p = torch.softmax(self.net(torch.tensor(np.stack(X))), 1).mean(0).numpy()
        L = int(getattr(self, "typical_len", 20))
        if self.search and n > 2.5 * L:
            # video longue (montee de la main, signe, descente, pauses...) : on cherche aussi le
            # passage qui ressemble le plus a un signe, fenetres de 1 a 2 gestes types
            W = [(a, a + w) for w in (L, int(1.5 * L), 2 * L) for a in range(0, n - w + 1, max(2, L // 4))]
            with torch.no_grad():
                P = torch.softmax(self.net(torch.tensor(np.stack([self._x(f[a:b]) for a, b in W]))), 1).numpy()
            best = P[int(P.max(1).argmax())]
            if best.max() > p.max():
                p = best
        return dict(zip(self.signs, p.astype(float)))

    search = False          # fenetres : mesure neutre (+1,7 avec trajets de repos, -1,7 format perso), off

    def predict(self, seq, top=3):
        """-> liste [(signe, proba)] des `top` signes les plus probables, et reconnu (bool) :
        False si le meilleur signe a une proba sous le seuil (geste inconnu ou ambigu)."""
        p = sorted(self.proba(seq).items(), key=lambda kv: -kv[1])
        return p[:top], p[0][1] >= self.threshold

    threshold = 0.4

    @classmethod
    def train(cls, data, epochs=25, seed=0, log=print, width=1.0, motion=True, balance=0.0, members=1,
              robust=False):
        """data : {signe: [sequences (T, 22 ou 24, 3)]}. Retourne un Recognizer entraine.
        motion : ajoute la direction et la vitesse du poignet (si l'emplacement est connu).
        balance : 0 = chaque geste compte pareil ; 1 = chaque SIGNE compte pareil (les signes
        peu fournis, comme ceux venus seulement d'ASL Citizen, sont tires plus souvent) ;
        entre les deux, poids 1 / (nombre de gestes du signe) ** balance.
        members : nombre de reseaux entraines (tirages differents) dont on moyenne les avis.
        robust : plus robuste aux differences entre signeurs : decalages propres a un signeur
        (_style) et melange de deux videos du MEME signe (nouveau « signeur » intermediaire)."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        label = {k: SYNONYMS.get(k, k) if SYNONYMS.get(k, k) in data else k for k in data}
        signs = sorted(set(label.values()))
        items = [(s, signs.index(label[k])) for k in sorted(data) for s in data[k] if len(s) >= 6]
        feats = [hand_features(trim(s)) for s, _ in items]          # calcule une seule fois
        n_loc = 2 * (items[0][0].shape[1] - 21)
        motion = motion and n_loc > 0
        allf = np.concatenate([_finish(f, motion) for f in feats])
        mu, sd = allf.mean(0), np.maximum(allf.std(0), 0.05)   # plancher : une colonne constante ne doit pas exploser
        rec = cls(signs, mu, sd, SignNet(allf.shape[1], len(signs), width))
        rec.motion = motion
        rec.typical_len = int(np.median([len(f) for f in feats]))
        rec.width = width
        labels = [y for _, y in items]
        w = None
        if balance:
            cnt = np.bincount(labels)
            w = [1.0 / cnt[y] ** balance for y in labels]
        nets = []
        for m in range(members):
            if m:
                torch.manual_seed(seed + m)
                rec.net = SignNet(allf.shape[1], len(signs), width)
                if log:
                    log(f"reseau {m + 1}/{members}")
            rec._fit(feats, labels, n_loc, epochs, 3e-3, np.random.default_rng(seed + m), log, weights=w,
                     robust=robust)
            nets.append(rec.net)
        if members > 1:
            rec.net = Ensemble(nets)
        return rec

    def _fit(self, feats, labels, n_loc, epochs, lr, rng, log, weights=None, robust=False):
        """Boucle d'entrainement commune (entrainement complet et adaptation)."""
        opt = torch.optim.AdamW(self.net.parameters(), 2e-3, weight_decay=1e-3)
        n = len(feats)
        steps = epochs * ((n + 63) // 64)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
        prob = None if weights is None else np.asarray(weights, float) / np.sum(weights)
        style_sd = None
        if robust:
            m = np.stack([x.mean(0) for x in feats])
            var = [m[idx].var(0) for idx in (np.where(np.array(labels) == y)[0] for y in set(labels)) if len(idx) > 1]
            style_sd = np.sqrt(np.mean(var, 0)).astype(np.float32)          # variation a l'interieur d'un signe
            if n_loc >= 10:
                style_sd[-4:] = 0                     # autre main : position de repos gardee exacte
        same = {}
        for j, y in enumerate(labels):
            same.setdefault(y, []).append(j)

        def sample(j):
            f = feats[j]
            if robust and rng.random() < MIX_SAME and len(same[labels[j]]) > 1:
                # deux videos du meme signe, mises a la meme duree et melangees
                g = dg._resample(feats[same[labels[j]][int(rng.integers(len(same[labels[j]])))]], len(f))
                lam = np.float32(rng.uniform(0.2, 0.8))
                mixed = lam * f + (1 - lam) * g
                if n_loc >= 10:
                    mixed[:, -4:] = f[:, -4:]        # autre main : pas de demi-position entre vue et repos
                f = mixed
            return _augment(f, rng, n_loc, style=style_sd)
        for ep in range(epochs):
            self.net.train()
            perm = rng.permutation(n) if prob is None else rng.choice(n, n, p=prob)
            tot = 0.0
            for i in range(0, len(perm), 64):
                b = perm[i:i + 64]
                X = torch.tensor(np.stack([self._x(sample(j)) for j in b]))
                y = torch.tensor([labels[j] for j in b])
                loss = nn.functional.cross_entropy(self.net(X), y, label_smoothing=0.1)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                tot += loss.item() * len(b)
            if log and (ep + 1) % 5 == 0:
                log(f"epoque {ep + 1}/{epochs} : perte {tot / n:.3f}")

    def adapt(self, perso, natives, epochs=10, share=0.25, seed=0, log=print):
        """Adapte une COPIE du modele aux videos de l'utilisateur.
        perso : {signe: [sequences]} (videos confirmees) ; natives : {signe: [sequences]}
        (un echantillon des natifs, rejoue pour ne pas les oublier). Les videos perso pesent
        `share` des exemples vus (elles sont peu nombreuses), avec les memes variations
        (vitesse, montee depuis le repos...). Taux d'apprentissage bas : on ajuste, on ne
        reapprend pas. Les signes inconnus du modele sont ignores."""
        import copy
        rng = np.random.default_rng(seed); torch.manual_seed(seed)
        new = copy.deepcopy(self)
        lab = lambda k: SYNONYMS.get(k, k) if SYNONYMS.get(k, k) in self.signs else k
        def items(d):
            return [(hand_features(trim(s[:, :self.n_points])), self.signs.index(lab(k)))
                    for k, v in d.items() if lab(k) in self.signs for s in v
                    if len(s) >= 6 and s.shape[1] >= self.n_points]
        P, N = items(perso), items(natives)
        if not P:
            raise ValueError("aucune video perso utilisable (signe inconnu du modele ?)")
        feats = [f for f, _ in P + N]; labels = [y for _, y in P + N]
        w = [share / len(P)] * len(P) + [(1 - share) / max(1, len(N))] * len(N)
        n_loc = 2 * (self.n_points - 21)
        new._fit(feats, labels, n_loc, epochs, 5e-4, rng, log, weights=w)
        new.n_perso = len(P)
        return new

    def save(self, path):
        torch.save({"signs": self.signs, "mu": torch.tensor(self.mu), "sd": torch.tensor(self.sd),
                    "n_in": int(len(self.mu)), "width": float(getattr(self, "width", 1.0)), "motion": bool(self.motion), "typical_len": int(getattr(self, "typical_len", 20)), "n_perso": int(getattr(self, "n_perso", 0)), "threshold": float(self.threshold),
                    "members": len(self.net.nets) if isinstance(self.net, Ensemble) else 1,
                    "state": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, weights_only=True)          # ne peut pas executer de code
        make = lambda: SignNet(d["n_in"], len(d["signs"]), float(d.get("width", 1.0)))
        m = int(d.get("members", 1))
        net = Ensemble([make() for _ in range(m)]) if m > 1 else make()
        net.load_state_dict(d["state"])
        rec = cls(d["signs"], d["mu"].numpy(), d["sd"].numpy(), net)
        rec.threshold = d["threshold"]
        rec.width = float(d.get("width", 1.0))
        rec.motion = bool(d.get("motion", False))
        rec.typical_len = int(d.get("typical_len", 20))
        rec.n_perso = int(d.get("n_perso", 0))
        return rec
