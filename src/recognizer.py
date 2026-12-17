"""Reconnaissance automatique du signe : quel signe la personne fait-elle ?

Pourquoi un modele a part ? Le coach (zone normale par signe) est fait pour juger UN signe :
compare a toutes les zones normales, il ne retrouve le bon signe que 30 % du temps (mesure sur
21 signes), car certaines zones tres larges (« hear ») attirent tous les gestes. Ici, un petit
reseau est entraine a DISTINGUER les signes entre eux (82 % de bon signe, 93 % dans le top 3).

Entree : les angles de la main + l'emplacement du poignet (src/features.py), ramenes a 32
instants. Reseau : 3 convolutions temporelles + moyenne et maximum dans le temps (~50 000
parametres, entraine en ~1-2 min sur CPU). Augmentations : vitesse, camera penchee, bruit,
debut/fin coupes, et format 'video perso' (ralenti, repete, pauses), pour reconnaitre aussi
les longues videos.
"""
import pathlib
import numpy as np
import torch
import torch.nn as nn

from src.features import hand_features, active_span
from src import degradations as dg

T = 32


class SignNet(nn.Module):
    def __init__(self, n_in, n_classes):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_in, 64, 5, padding=2), nn.GELU(), nn.Dropout(0.2),
            nn.Conv1d(64, 96, 5, padding=2), nn.GELU(), nn.Dropout(0.2),
            nn.Conv1d(96, 128, 3, padding=1), nn.GELU())
        self.head = nn.Linear(256, n_classes)

    def forward(self, x):                      # x : (B, T, F)
        h = self.conv(x.transpose(1, 2))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1))


def _fixed(f):
    t = np.linspace(0, len(f) - 1, T)
    return np.stack([np.interp(t, np.arange(len(f)), f[:, j]) for j in range(f.shape[1])], 1).astype(np.float32)


def trim(seq, min_len=6):
    """Retire la main immobile avant et apres le signe (comme le coach)."""
    if len(seq) <= 30:
        return seq
    a, b = active_span(seq, min_len=min_len)
    return seq[a:b]


def _augment(s, rng):
    if rng.random() < 0.3:                      # format video perso : lent, repete, pauses
        from src.reliability import long_version
        s = long_version(s, rng)
    else:
        s = dg.speed(s, float(rng.uniform(0.7, 1.4)))
    if rng.random() < 0.5:
        s = dg.camera_roll(s, float(rng.uniform(-15, 15)))
    if rng.random() < 0.5:
        s = dg.jitter(s, 0.01, rng)
    n = len(s)
    a, b = int(rng.uniform(0, 0.15) * n), n - int(rng.uniform(0, 0.15) * n)
    return trim(s[a:max(b, a + 6)])


class Recognizer:
    def __init__(self, signs, mu, sd, net):
        self.signs, self.mu, self.sd, self.net = list(signs), mu, sd, net

    def _x(self, seq):
        return _fixed((hand_features(seq) - self.mu) / self.sd)

    def proba(self, seq):
        """Probabilite de chaque signe pour une sequence (T, 22, 3). -> dict signe -> proba."""
        self.net.eval()
        with torch.no_grad():
            p = torch.softmax(self.net(torch.tensor(self._x(trim(seq)))[None]), 1)[0].numpy()
        return dict(zip(self.signs, p.astype(float)))

    def predict(self, seq, top=3):
        """-> liste [(signe, proba)] des `top` signes les plus probables, et reconnu (bool) :
        False si le meilleur signe a une proba sous le seuil (geste inconnu ou ambigu)."""
        p = sorted(self.proba(seq).items(), key=lambda kv: -kv[1])
        return p[:top], p[0][1] >= self.threshold

    threshold = 0.4

    @classmethod
    def train(cls, data, epochs=25, seed=0, log=print):
        """data : {signe: [sequences (T, 22, 3)]}. Retourne un Recognizer entraine."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        signs = sorted(data)
        items = [(s, signs.index(k)) for k in signs for s in data[k] if len(s) >= 6]
        allf = np.concatenate([hand_features(s) for s, _ in items])
        mu, sd = allf.mean(0), allf.std(0) + 1e-6
        rec = cls(signs, mu, sd, SignNet(allf.shape[1], len(signs)))
        opt = torch.optim.AdamW(rec.net.parameters(), 2e-3, weight_decay=1e-3)
        for ep in range(epochs):
            rec.net.train()
            perm = rng.permutation(len(items))
            tot = 0.0
            for i in range(0, len(perm), 64):
                b = perm[i:i + 64]
                X = torch.tensor(np.stack([rec._x(_augment(items[j][0], rng)) for j in b]))
                y = torch.tensor([items[j][1] for j in b])
                loss = nn.functional.cross_entropy(rec.net(X), y, label_smoothing=0.1)
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * len(b)
            if log and (ep + 1) % 5 == 0:
                log(f"epoque {ep + 1}/{epochs} : perte {tot / len(items):.3f}")
        return rec

    def save(self, path):
        torch.save({"signs": self.signs, "mu": torch.tensor(self.mu), "sd": torch.tensor(self.sd),
                    "n_in": int(len(self.mu)), "threshold": float(self.threshold),
                    "state": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, weights_only=True)          # ne peut pas executer de code
        net = SignNet(d["n_in"], len(d["signs"]))
        net.load_state_dict(d["state"])
        rec = cls(d["signs"], d["mu"].numpy(), d["sd"].numpy(), net)
        rec.threshold = d["threshold"]
        return rec
