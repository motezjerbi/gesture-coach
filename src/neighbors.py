"""Vote des plus proches videos d'entrainement, combine au modele.

Constat (diagnose_signes.py chez Lolo) : des signes appris parfaitement sur leurs videos
d'entrainement mais rates chez les signeurs de test ; pour certains, la video d'entrainement la
plus ressemblante est plus souvent du bon signe que la reponse du modele. Ici, chaque signe
recoit un score selon la distance de sa video d'entrainement la plus proche (memes
caracteristiques que le modele : 32 instants, normalisees), transforme en probabilites, puis
melange aux probabilites du modele :  p = (1 - w) p_modele + w p_voisins.
Aucun reentrainement. La temperature est fixee sans regarder les etiquettes : mediane des
distances au plus proche voisin entre videos d'entrainement.
"""
import numpy as np
from src.features import hand_features
from src.recognizer import trim, _finish, SYNONYMS


class NeighborVote:
    def __init__(self, rec, data):
        """data : {signe: [sequences d'entrainement]} (signeurs train / val, jamais test)."""
        self.rec = rec
        X, y = [], []
        for k, v in data.items():
            lab = SYNONYMS.get(k, k) if SYNONYMS.get(k, k) in rec.signs else k
            if lab not in rec.signs:
                continue
            for s in v:
                if len(s) >= 6 and s.shape[1] >= rec.n_points:
                    X.append(self._embed(s)); y.append(rec.signs.index(lab))
        self.X, self.y = np.stack(X), np.array(y)
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(self.X))[:300]
        nn = []
        for i in idx:
            d = np.linalg.norm(self.X - self.X[i], axis=1)
            d = d[d > 1e-6]                          # sans elle-meme ni ses copies exactes
            if len(d):
                nn.append(d.min())
        self.tau = max(float(np.median(nn)) if nn else 1.0, 1e-3)

    def _embed(self, s):
        f = hand_features(trim(s[:, :self.rec.n_points]))
        return ((_finish(f, self.rec.motion) - self.rec.mu) / self.rec.sd).ravel().astype(np.float32)

    def knn_proba(self, seq):
        d = np.linalg.norm(self.X - self._embed(seq), axis=1)
        dmin = np.full(len(self.rec.signs), np.inf)
        np.minimum.at(dmin, self.y, d)
        ok = np.isfinite(dmin)
        p = np.zeros(len(dmin))
        p[ok] = np.exp(-(dmin[ok] - dmin[ok].min()) / self.tau)
        return p / p.sum()

    def proba(self, seq, w=0.3):
        pm = np.array([self.rec.proba(seq)[s] for s in self.rec.signs])
        p = (1 - w) * pm + w * self.knn_proba(seq)
        return dict(zip(self.rec.signs, p.astype(float)))

    def predict(self, seq, w=0.3, top=3):
        p = sorted(self.proba(seq, w).items(), key=lambda kv: -kv[1])
        return p[:top], p[0][1] >= self.rec.threshold
