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


def long_version(g, rng):
    """Un bon geste mis au format 'video perso' : plus lent, fait 1 a 3 fois (aller, retour...),
    avec des pauses avant et apres. Sert a calibrer le jugement du geste entier."""
    from src.degradations import speed
    reps = [g if r % 2 == 0 else g[::-1] for r in range(int(rng.integers(1, 4)))]
    x = speed(np.concatenate(reps), float(rng.uniform(0.35, 0.9)))
    n0, n1 = (int(rng.uniform(0.5, 1.5) * len(g)) for _ in range(2))
    return np.concatenate([np.repeat(x[:1], n0, 0), x, np.repeat(x[-1:], n1, 0)])


class ReliableCoach:
    """mode 'entier' : sur une video longue, TOUS les passages du geste sont juges et le verdict
    porte sur le moins reussi ; sa p-valeur est corrigee (Bonferroni : p x nombre de passages)
    pour que la garantie de fausse alarme tienne malgre les essais multiples.
    mode 'meilleur' (ancien) : seul le passage le plus ressemblant au geste type est juge."""

    def __init__(self, scorer, alpha=0.10, alpha_quality=0.05, mode="entier"):
        self.scorer, self.alpha, self.alpha_q, self.mode = scorer, alpha, alpha_quality, mode

    def fit(self, refs, folds=3, versions=3, seed=0):
        import copy
        from src.scorers import canonical
        template = copy.deepcopy(self.scorer)
        self.scorer.fit(refs)
        self.cal = np.asarray(self.scorer.train_badness)
        self.cal_q = np.array([jitter_index(v) for v in self.scorer.refs.values()])
        self.cal_long = None
        if self.mode == "entier" and hasattr(self.scorer, "passages"):
            # calibration du 'geste entier' : des natifs JAMAIS VUS par le scoreur (validation
            # croisee en `folds` parts), mis au format video perso, notes comme un eleve le serait
            rng = np.random.default_rng(seed)
            keys = list(refs)
            order = rng.permutation(len(keys))
            vals = []
            for f in range(folds):
                held = [keys[i] for i in order[f::folds]]
                sc = copy.deepcopy(template).fit({k: refs[k] for k in keys if k not in held})
                for k in held:
                    g = canonical(refs[k])
                    if not sc.can_judge(g)[0]:
                        continue
                    for _ in range(versions):
                        vals.append(self._whole_stat(sc, canonical(long_version(g, rng)))[0])
            self.cal_long = np.asarray(vals)
        return self

    @staticmethod
    def _whole_stat(scorer, s):
        """Note du geste entier = moyenne des notes de tous ses passages ; + le pire passage."""
        spans = scorer.passages(s)
        bs = np.array([scorer.badness(s[a:b]) for a, b in spans])
        return float(bs.mean()), spans[int(np.argmax(bs))], len(spans)

    def judge(self, seq):
        """-> dict(statut, p, note, raisons). statut : 'conforme', 'faute', 'incertain', 'abstention'."""
        ok, why = self.scorer.can_judge(seq) if hasattr(self.scorer, "can_judge") else (True, "")
        if not ok:
            return {"statut": "abstention", "p": None, "note": None, "raisons": [why]}
        pq = conformal_p(jitter_index(seq), self.cal_q)
        if pq <= self.alpha_q:
            return {"statut": "abstention", "p": None, "note": None,
                    "raisons": ["video trop bruitee (main mal detectee) : meilleure lumiere, main entiere dans l'image"]}
        spans = None
        if self.mode == "entier" and getattr(self, "cal_long", None) is not None:
            from src.scorers import canonical
            s = canonical(seq)
            spans = self.scorer.passages(s)
        if spans and len(spans) > 1:
            stat, worst, _ = self._whole_stat(self.scorer, s)
            p = conformal_p(stat, self.cal_long)
            note = self.scorer.score(s[worst[0]:worst[1]])
        else:
            p = conformal_p(self.scorer.badness(seq), self.cal)
            note = self.scorer.score(seq)
            worst = None
        if p <= self.alpha / 2:
            statut = "faute"
        elif p <= 2 * self.alpha:
            statut = "incertain"
        else:
            statut = "conforme"
        return {"statut": statut, "p": p, "note": note, "raisons": [],
                "passage": worst, "n_passages": len(spans) if spans else 1}
