"""Scoreurs de qualite d'un geste. Tous suivent la meme interface :

    s = Scoreur(...).fit(dico_de_sequences_de_reference)
    s.badness(seq)  -> nombre >= 0, plus c'est grand plus le geste est loin de la norme
    s.score(seq)    -> note /100 (calibree sur les references)

Cette interface permet au banc d'essai de comparer n'importe quel modele,
du simple DTW d'aujourd'hui au futur encodeur appris.
"""
import numpy as np
from src.compare import dtw
from src.preprocessing import normalize


def canonical(seq):
    """Meme normalisation que le pretraitement (poignet a l'origine, taille 1).
    Un eventuel 22e point (emplacement) est garde tel quel."""
    seq = np.asarray(seq, dtype=np.float32)
    if seq.shape[1] == 21:
        return normalize(seq, "right_hand")
    out = seq.copy()
    out[:, :21] = normalize(seq[:, :21], "right_hand")
    return out


class Scorer:
    name = "base"

    def fit(self, refs):
        self.refs = {k: canonical(v) for k, v in refs.items()}
        self._fit()
        d = np.array(self._train_badness())
        self.good, self.bad = np.percentile(d, 10), d.max()
        self.pop_std = d.std() + 1e-9
        self.train_badness = d          # notes 'leave-one-out' des references (calibration)
        return self

    def score(self, seq):
        b = self.badness(seq)
        return float(np.clip(100 * (self.bad - b) / (self.bad - self.good + 1e-9), 0, 100))

    # a definir dans chaque scoreur
    def _fit(self): ...
    def _train_badness(self): ...
    def badness(self, seq): ...


class SingleExpertDTW(Scorer):
    """Base actuelle du projet : distance DTW a UN expert (le medoide des references)."""
    name = "expert_unique_dtw"

    def _fit(self):
        keys = list(self.refs)
        M = np.zeros((len(keys), len(keys)))
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                M[i, j] = M[j, i] = dtw(self.refs[keys[i]], self.refs[keys[j]])[0]
        self.expert_key = keys[int(M.sum(1).argmin())]
        self.expert = self.refs[self.expert_key]
        self._M, self._keys = M, keys

    def _train_badness(self):
        e = self._keys.index(self.expert_key)
        return [self._M[e, i] for i in range(len(self._keys)) if i != e]

    def badness(self, seq):
        return dtw(canonical(seq), self.expert)[0]


class KNearestDTW(Scorer):
    """Premier pas vers le 'manifold expert' : distance moyenne aux k references les plus proches."""
    name = "k_voisins_dtw"

    def __init__(self, k=5):
        self.k = k

    def _fit(self):
        keys = list(self.refs)
        M = np.full((len(keys), len(keys)), np.inf)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                M[i, j] = M[j, i] = dtw(self.refs[keys[i]], self.refs[keys[j]])[0]
        self._M = M

    def _train_badness(self):   # leave-one-out : chaque reference contre les autres
        return [np.sort(row)[:self.k].mean() for row in self._M]

    def badness(self, seq):
        s = canonical(seq)
        d = np.sort([dtw(s, r)[0] for r in self.refs.values()])
        return float(d[:self.k].mean())
