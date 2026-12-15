"""Phase 3 : encodeur de gestes appris (Transformer temporel), pre-entraine sans etiquettes.

Entree, a chaque image : les angles de la main (src/features.py : flexions, ecartements,
orientation) + l'emplacement du poignet s'il est connu. Ces entrees sont deja insensibles a
la camera penchee et a la taille de la main.
Sortie : un vecteur de dimension `dim` par image, qui tient compte du contexte (ce qui
se passe avant et apres dans le geste).

Pre-entrainement auto-supervise (aucune note de qualite, aucun nom de signe) :
  1. Reconstruction masquee : on cache 25 % des images, le modele doit les retrouver.
     -> il apprend la dynamique normale d'un geste.
  2. Invariance aux NUISANCES : deux versions du meme geste (vitesse differente, images
     perdues, bruit capteur) doivent avoir le meme resume, et des gestes differents des
     resumes differents (perte contrastive InfoNCE).
     -> le resume ignore ce qui n'est pas une faute.
Les FAUTES du banc d'essai ne sont jamais utilisees a l'entrainement (sinon le banc
ne prouverait plus rien).

Ensuite, EncoderScorer reutilise toute la 'zone normale' (src/manifold.py) en remplacant
les angles par les vecteurs appris.
"""
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.features import hand_features
from src import degradations as dg
from src.manifold import ManifoldScorer

MAX_LEN = 64


def seq_features(seq):
    """(T, 21|22, 3) -> (T, F) angles (+ emplacement), en float32."""
    return hand_features(seq).astype(np.float32)


class GestureEncoder(nn.Module):
    def __init__(self, n_in, dim=64, layers=3, heads=4, dropout=0.1):
        super().__init__()
        self.n_in, self.dim = n_in, dim
        self.inp = nn.Linear(n_in, dim)
        self.mask_token = nn.Parameter(torch.zeros(dim))
        pe = torch.zeros(MAX_LEN, dim)
        pos = torch.arange(MAX_LEN).unsqueeze(1)
        div = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.recon = nn.Linear(dim, n_in)                       # tete de reconstruction
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 32))  # tete contrastive
        self.register_buffer("mean", torch.zeros(n_in))
        self.register_buffer("std", torch.ones(n_in))

    def forward(self, x, pad, mask=None):
        """x (B, T, n_in) brut ; pad (B, T) True = image de remplissage ; mask (B, T) True = cachee."""
        h = self.inp((x - self.mean) / self.std)
        if mask is not None:
            h = torch.where(mask.unsqueeze(-1), self.mask_token.expand_as(h), h)
        h = h + self.pe[: h.shape[1]]
        return self.norm(self.body(h, src_key_padding_mask=pad))

    @torch.no_grad()
    def embed(self, feats):
        """(T, n_in) numpy -> (T, dim) numpy (au-dela de MAX_LEN : fenetres successives)."""
        self.eval()
        out = []
        for s in range(0, len(feats), MAX_LEN):
            x = torch.from_numpy(feats[s:s + MAX_LEN]).unsqueeze(0)
            pad = torch.zeros(1, x.shape[1], dtype=torch.bool)
            out.append(self(x, pad)[0].numpy())
        return np.concatenate(out).astype(np.float64)


# ---------- donnees et augmentations (nuisances uniquement) ----------

def _crop(seq, rng):
    if len(seq) <= MAX_LEN:
        return seq
    s = rng.integers(0, len(seq) - MAX_LEN + 1)
    return seq[s:s + MAX_LEN]


def nuisance_view(seq, rng):
    """Une version du geste qui differe seulement par des nuisances."""
    x = dg.speed(seq, float(np.exp(rng.uniform(np.log(0.7), np.log(1.4)))))
    x = dg.frame_drop(x, rng.uniform(0, 0.2), rng)
    x = dg.jitter(x, rng.uniform(0, 0.01), rng)
    x = dg.camera_roll(x, rng.uniform(-15, 15))
    if len(x) < 4:
        x = seq
    return _crop(x, rng)


def _batch(feat_list):
    T = max(len(f) for f in feat_list)
    x = np.zeros((len(feat_list), T, feat_list[0].shape[1]), np.float32)
    pad = np.ones((len(feat_list), T), bool)
    for i, f in enumerate(feat_list):
        x[i, :len(f)], pad[i, :len(f)] = f, False
    return torch.from_numpy(x), torch.from_numpy(pad)


def _pool(h, pad):
    keep = (~pad).unsqueeze(-1).float()
    return (h * keep).sum(1) / keep.sum(1).clamp(min=1)


def train_encoder(seqs, epochs=30, batch=64, dim=64, layers=3, lr=1e-3, mask_frac=0.25,
                  w_contrast=1.0, temperature=0.1, seed=0, log=print):
    """Pre-entraine un GestureEncoder sur une liste de sequences (T, 21|22, 3)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    seqs = [s for s in seqs if len(s) >= 8]
    feats0 = [seq_features(_crop(s, rng)) for s in seqs]
    allf = np.concatenate(feats0)
    model = GestureEncoder(allf.shape[1], dim, layers)
    model.mean.copy_(torch.from_numpy(allf.mean(0)))
    model.std.copy_(torch.from_numpy(allf.std(0) + 1e-3))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(seqs) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    history = []
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(seqs))
        tot = {"recon": 0.0, "contrast": 0.0}
        for b in range(0, len(order), batch):
            idx = order[b:b + batch]
            if len(idx) < 4:
                continue
            v1 = [seq_features(nuisance_view(seqs[i], rng)) for i in idx]
            v2 = [seq_features(nuisance_view(seqs[i], rng)) for i in idx]
            x1, p1 = _batch(v1)
            x2, p2 = _batch(v2)
            # 1) reconstruction masquee (sur la vue 1)
            m = (torch.rand(p1.shape) < mask_frac) & ~p1
            h1m = model(x1, p1, m)
            target = (x1 - model.mean) / model.std
            recon = F.mse_loss(model.recon(h1m)[m], target[m]) if m.any() else torch.tensor(0.0)
            # 2) contrastif entre les deux vues (sans masque)
            z1 = F.normalize(model.proj(_pool(model(x1, p1), p1)), dim=-1)
            z2 = F.normalize(model.proj(_pool(model(x2, p2), p2)), dim=-1)
            logits = z1 @ z2.T / temperature
            labels = torch.arange(len(idx))
            contrast = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
            loss = recon + w_contrast * contrast
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot["recon"] += recon.item() * len(idx); tot["contrast"] += contrast.item() * len(idx)
        h = {k: v / len(seqs) for k, v in tot.items()}
        history.append(h)
        log(f"  epoque {ep + 1:3d}/{epochs} : reconstruction {h['recon']:.3f}, contrastif {h['contrast']:.3f}")
    model.eval()
    return model, history


def save(model, path, meta=None):
    torch.save({"n_in": model.n_in, "dim": model.dim, "layers": len(model.body.layers),
                "state": model.state_dict(), "meta": meta or {}}, path)


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)   # pas de code arbitraire
    model = GestureEncoder(ck["n_in"], ck["dim"], ck["layers"])
    model.load_state_dict(ck["state"])
    model.eval()
    return model


# ---------- scoreur ----------

class EncoderScorer(ManifoldScorer):
    """Hybride : la FORME du geste est jugee dans l'espace appris (zone normale des vecteurs de
    l'encodeur), le RYTHME, la COMPLETUDE et l'AMPLITUDE restent mesures sur les angles (v2).

    Pourquoi : l'encodeur est entraine a ignorer la vitesse ; un arret au milieu du geste
    s'y voit donc mal (et ses vecteurs changent a chaque image a cause de la position dans
    le temps). Les angles, eux, restent figes pendant une hesitation.
    """
    name = "encodeur_v3"

    def __init__(self, model, dba_iters=3, trim=True):
        super().__init__(dba_iters, trim)
        self.model = model

    def _fit(self):
        super()._fit()                      # bande normale des ANGLES (v2), comme reference
        self._angles = (self.mu, self.sd, self.amp_ref, self._A, self._feats)
        emb = [self._embed(v) for v in self.refs.values()]
        A = self._band_from(emb)
        self.emu, self.esd = self._band(A)
        self._eA, self._efeats = A, emb

    def _band_from(self, feats):
        """Prototype DBA + projection, comme ManifoldScorer._fit, mais sur d'autres vecteurs."""
        from src.manifold import _euclid_cost, _project
        from src.compare import align
        K = len(feats)
        M = np.zeros((K, K))
        for a in range(K):
            for b in range(a + 1, K):
                M[a, b] = M[b, a] = align(_euclid_cost(feats[a], feats[b]))[0]
        lens = np.array([len(f) for f in feats])
        ok = (lens >= 0.67 * self.median_len) & (lens <= 1.5 * self.median_len)
        cand = np.where(ok)[0] if ok.any() else np.arange(K)
        proto = feats[int(cand[M[np.ix_(cand, cand)].sum(1).argmin()])]
        euclid = lambda x, p: align(_euclid_cost(x, p))
        for _ in range(self.dba_iters):
            A = np.stack([_project(f, proto, euclid) for f in feats])
            proto = A.mean(0)
        return A

    def _embed(self, seq):
        f = seq_features(seq)
        if f.shape[1] != self.model.n_in:
            raise ValueError(f"l'encodeur attend {self.model.n_in} caracteristiques, recu {f.shape[1]} "
                             "(emplacement present a l'entrainement mais pas ici, ou l'inverse)")
        return self.model.embed(f)

    def _hybrid(self, seq_angles, seq_emb, band_angles, band_emb, amp_ref):
        c = self._components(seq_angles, band_angles[0], band_angles[1], amp_ref)
        ce = self._components(seq_emb, band_emb[0], band_emb[1], 1.0)
        c[0], c[1] = ce[0], ce[1]            # forme et faute locale : espace appris
        return c

    def _train_badness(self):
        K = len(self._feats)
        comps = []
        for k in range(K):
            keep = np.arange(K) != k
            mu, sd = self._band(self._A[keep])
            emu, esd = self._band(self._eA[keep])
            amp = np.median([self._amp(g) for i, g in enumerate(self._feats) if i != k])
            comps.append(self._hybrid(self._feats[k], self._efeats[k], (mu, sd), (emu, esd), amp))
        comps = np.array(comps)
        import src.manifold as mf
        self.center = np.median(comps, 0)
        self.scale = np.maximum(comps.std(0), mf.MIN_SCALE)
        self.ref_components = comps
        return [self._combine(c) for c in comps]

    def badness(self, seq):
        from src.scorers import canonical
        s = self._prep(seq)
        c = self._hybrid(self._feat(s), self._embed(s), (self.mu, self.sd), (self.emu, self.esd), self.amp_ref)
        return self._combine(c)

    def components_z(self, seq):
        from src.scorers import canonical
        from src.manifold import COMPONENTS
        s = self._prep(seq)
        c = self._hybrid(self._feat(s), self._embed(s), (self.mu, self.sd), (self.emu, self.esd), self.amp_ref)
        return dict(zip(COMPONENTS, (c - self.center) / self.scale))

    def explain(self, seq, top=3):
        raise NotImplementedError("explications : utiliser ManifoldScorer (angles lisibles)")


class EnsembleScorer(EncoderScorer):
    """Ensemble v2 + encodeur : toutes les composantes des deux modeles, chacune comparee
    aux references, puis combinees. La forme est jugee DEUX fois (angles lisibles et espace
    appris) : un geste doit etre normal pour les deux."""
    name = "ensemble_v2_v3"
    COMPONENTS = ["forme", "faute_locale", "rythme", "completude", "amplitude",
                  "forme_apprise", "faute_locale_apprise"]

    def _hybrid(self, seq_angles, seq_emb, band_angles, band_emb, amp_ref):
        c = self._components(seq_angles, band_angles[0], band_angles[1], amp_ref)
        ce = self._components(seq_emb, band_emb[0], band_emb[1], 1.0)
        return np.concatenate([c, ce[:2]])

    def _train_badness(self):
        import src.manifold as mf
        old = mf.MIN_SCALE
        mf.MIN_SCALE = np.concatenate([old, old[:2]])
        try:
            return super()._train_badness()
        finally:
            mf.MIN_SCALE = old

    def components_z(self, seq):
        from src.scorers import canonical
        s = self._prep(seq)
        c = self._hybrid(self._feat(s), self._embed(s), (self.mu, self.sd), (self.emu, self.esd), self.amp_ref)
        return dict(zip(self.COMPONENTS, (c - self.center) / self.scale))
