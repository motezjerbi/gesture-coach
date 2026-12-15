"""Phase 4 : un coach qui sait douter.

1. Verdict a fausse alarme GARANTIE (prediction conforme).
   Chaque reference (signeur natif) a deja ete jugee par un modele construit sans elle
   (leave-one-out). Pour un nouveau geste de 'badness' b, la p-valeur conforme est
       p = (1 + nombre de references avec badness >= b) / (n + 1).
   Si le geste vient de la meme population que les natifs, P(p <= alpha) <= alpha :
   avec alpha = 10 %, un bon geste est signale a tort au plus 1 fois sur 10, quelles que
   soient la forme des donnees et la qualite du modele. C'est une garantie mathematique,
   pas une estimation (hypothese : echangeabilite des gestes).

   Regle du coach (alpha = 10 %) :
     p <= alpha/2 (5 %)        -> 'faute'     : un bon geste n'est classe ainsi que <= 5 % du temps ;
     alpha/2 < p <= 2 alpha    -> 'incertain' : zone grise, le coach demande de refaire le geste ;
     p > 2 alpha (20 %)        -> 'conforme'.

2. Abstention sur video douteuse : trop courte ou trop longue (can_judge), ou trop bruitee
   (tremblement image par image des angles, compare aux references par la meme regle
   conforme). Le coach ne note pas : il demande une meilleure video.
"""
import numpy as np
from src.features import hand_features


def conformal_p(value, calibration):
    cal = np.asarray(calibration)
    return float((1 + np.sum(cal >= value)) / (len(cal) + 1))


def jitter_index(seq):
    """Bruit image par image : amplitude moyenne des 'zigzags' des angles de la main
    (2e difference dans le temps, en radians). Un mouvement lisse donne peu de zigzags,
    une detection instable beaucoup. Insensible a la taille de la main et a la camera."""
    f = hand_features(seq, smooth=1)[:, :22]
    if len(f) < 4:
        return np.inf
    return float(np.median(np.abs(np.diff(f, n=2, axis=0))))


class ReliableCoach:
    def __init__(self, scorer, alpha=0.10, alpha_quality=0.05):
        self.scorer, self.alpha, self.alpha_q = scorer, alpha, alpha_quality

    def fit(self, refs):
        self.scorer.fit(refs)
        self.cal = np.asarray(self.scorer.train_badness)
        self.cal_q = np.array([jitter_index(v) for v in self.scorer.refs.values()])
        return self

    def judge(self, seq):
        """-> dict(statut, p, note, raisons). statut : 'conforme', 'faute', 'incertain', 'abstention'."""
        ok, why = self.scorer.can_judge(seq) if hasattr(self.scorer, "can_judge") else (True, "")
        if not ok:
            return {"statut": "abstention", "p": None, "note": None, "raisons": [why]}
        pq = conformal_p(jitter_index(seq), self.cal_q)
        if pq <= self.alpha_q:
            return {"statut": "abstention", "p": None, "note": None,
                    "raisons": ["video trop bruitee (main mal detectee) : meilleure lumiere, main entiere dans l'image"]}
        b = self.scorer.badness(seq)
        p = conformal_p(b, self.cal)
        note = self.scorer.score(seq)
        if p <= self.alpha / 2:
            statut = "faute"
        elif p <= 2 * self.alpha:
            statut = "incertain"
        else:
            statut = "conforme"
        return {"statut": statut, "p": p, "note": note, "raisons": []}
