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

    def __init__(self, scorer, alpha=0.10, alpha_quality=0.05, mode="entier", aspects=False, short_folds=3,
                 directional=False):
        """short_folds : calibration des gestes courts sur des natifs jamais vus, en combien de
        parts (3 = les memes que pour les videos longues ; 'loo' = chaque natif juge par un scoreur
        construit sur tous les autres : moins prudent, car le scoreur garde n - 1 natifs ;
        'ancien' = train_badness, biaise, garde pour comparer)."""
        self.scorer, self.alpha, self.alpha_q, self.mode = scorer, alpha, alpha_quality, mode
        self.short_folds = short_folds
        self.directional = directional and hasattr(scorer, "finger_report")
        self.aspects = aspects and hasattr(scorer, "finger_report")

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
            vals, vals_short, asp_short, asp_long = [], [], [], []
            dir_short, dir_long = [], []
            for f in range(folds):
                held = [keys[i] for i in order[f::folds]]
                sc = copy.deepcopy(template).fit({k: refs[k] for k in keys if k not in held})
                for k in held:
                    g = canonical(refs[k])
                    if not sc.can_judge(g)[0]:
                        continue
                    vals_short.append(sc.badness(g))
                    if self.directional:
                        dir_short.append(self._dir_vec(sc, g))
                    if self.aspects:
                        asp_short.append(self._aspect_vec(sc, g))
                    for _ in range(versions):
                        gl = canonical(long_version(g, rng))
                        vals.append(self._whole_stat(sc, gl)[0])
                        if self.directional:
                            dir_long.append(self._dir_vec(sc, gl))
                        if self.aspects:
                            asp_long.append(self._aspect_vec(sc, gl))
            self.cal_long = np.asarray(vals)
            # geste court : calibre aussi sur des natifs JAMAIS VUS par le scoreur. train_badness
            # (bande sans la reference, mais centre et echelle des composantes calcules AVEC elle)
            # sous-estimait l'ecart des natifs ; avec la regle « plus loin que tous les natifs »,
            # 10,2 % de bons gestes de signeurs webcam jamais vus etaient des fautes (attendu <= 5,3 %).
            if self.short_folds not in (3, "ancien"):
                k_f = len(keys) if self.short_folds == "loo" else int(self.short_folds)
                vals_short, dir_short = [], []
                for f in range(k_f):
                    held = [keys[i] for i in order[f::k_f]]
                    sc = copy.deepcopy(template).fit({k: refs[k] for k in keys if k not in held})
                    for k in held:
                        g = canonical(refs[k])
                        if sc.can_judge(g)[0]:
                            vals_short.append(sc.badness(g))
                            if self.directional:
                                dir_short.append(self._dir_vec(sc, g))
            if len(vals_short) >= 10 and self.short_folds != "ancien":
                self.cal = np.asarray(vals_short)
            if self.aspects:
                self._set_aspect_cal(np.array(asp_short), np.array(asp_long))
            if self.directional and len(dir_short) == len(self.cal) and len(dir_long) == len(vals):
                self.dir_cal = {"court": self._joint_cal(self.cal, np.array(dir_short)),
                                "long": self._joint_cal(self.cal_long, np.array(dir_long))}
        return self

    # ---- tests orientes : « trop petit / trop ample », « doigt trop plie / pas assez » ----
    DIR_NAMES = ["amplitude"] + ["pouce", "index", "majeur", "annulaire", "auriculaire"]

    @staticmethod
    def _dir_vec(scorer, s):
        """Ecarts SIGNES, moyennes sur les passages du geste : amplitude (log du rapport a celle
        des natifs : < 0 = trop petit) et flexion moyenne de chaque doigt par rapport aux natifs
        (> 0 = trop plie). Generiques : rien n'y est calque sur la fabrication des fautes simulees."""
        spans = scorer.passages(s) if hasattr(scorer, "passages") else [(0, len(s))]
        rows = []
        for a, b in spans:
            part = s[a:b]
            f = scorer._feat(scorer._prep(part))
            amp = np.log(scorer._amp(f) / scorer.amp_ref)
            rows.append([amp] + [sens for _, sens in scorer.finger_report(part).values()])
        return np.mean(rows, 0)

    @staticmethod
    def _zs(b, v, B, V):
        """Ecarts standardises (mediane / ecart absolu median des natifs donnes) : ecart global
        (seulement le cote « trop loin ») et chaque ecart oriente (les deux sens, signe garde)."""
        X = np.column_stack([B, V])
        med = np.median(X, 0)
        mad = np.maximum(1.4826 * np.median(np.abs(X - med), 0), 1e-6)
        z = (np.r_[b, v] - med) / mad
        z[0] = max(z[0], 0.0)
        return z

    def _joint_cal(self, B, V):
        """Loi du PIRE ecart standardise (ecart global + 6 ecarts orientes) chez des natifs jamais
        vus, chacun standardise sans lui : la combinaison est calibree d'un bloc, donc ajouter des
        tests ne multiplie pas les fausses fautes. (Une premiere version combinait des p-valeurs
        par rangs : avec 18 natifs et 13 tests, la plus petite tombait presque toujours au plancher
        1/18, et plus rien n'etait detecte.)"""
        m = [np.abs(self._zs(B[i], V[i], np.delete(B, i), np.delete(V, i, 0))).max() for i in range(len(B))]
        return dict(B=B, V=V, m=np.array(m))

    def _joint_p(self, b, v, cal):
        z = self._zs(b, v, cal["B"], cal["V"])
        k = int(np.argmax(np.abs(z)))
        p = conformal_p(np.abs(z[k]), cal["m"])
        which = None if k == 0 else (self.DIR_NAMES[k - 1], "trop" if z[k] > 0 else "pas assez")
        return p, which

    # ---- controle par aspect : chaque doigt et chaque composante ont leur propre seuil ----
    @staticmethod
    def _aspect_vec(scorer, s):
        """Ecart de chaque aspect (5 composantes + 5 doigts), moyenne sur les passages du geste."""
        spans = scorer.passages(s) if hasattr(scorer, "passages") else [(0, len(s))]
        rows = []
        for a, b in spans:
            part = s[a:b]
            rows.append(list(scorer.components_z(part).values())
                        + [z for z, _ in scorer.finger_report(part).values()])
        return np.mean(rows, 0)

    def _set_aspect_cal(self, short, long):
        """Pour chaque format (court / long) : les valeurs de chaque aspect chez les natifs jamais
        vus, et la loi du « pire aspect » (plus petite p-valeur par aspect). Le verdict par aspect
        est calibre sur ce PIRE aspect : tester 10 aspects ne multiplie pas les fausses fautes."""
        self.cal_aspects = {}
        for name, A in (("court", short), ("long", long)):
            if len(A) < 5:
                continue
            minp = np.array([min(conformal_p(a[k], A[:, k]) for k in range(A.shape[1])) for a in A])
            self.cal_aspects[name] = (A, -minp)

    def aspect_p(self, s, long):
        """p-valeur du pire aspect (corrigee pour le nombre d'aspects), ou None."""
        cal = getattr(self, "cal_aspects", {}).get("long" if long else "court")
        if cal is None:
            return None, None
        A, M = cal
        v = self._aspect_vec(self.scorer, s)
        ps = [conformal_p(v[k], A[:, k]) for k in range(len(v))]
        return conformal_p(-min(ps), M), int(np.argmin(ps))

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
        direction = None
        if self.directional and getattr(self, "dir_cal", None):
            from src.scorers import canonical
            long = bool(spans and len(spans) > 1)
            b = stat if long else self.scorer.badness(seq)
            p, direction = self._joint_p(b, self._dir_vec(self.scorer, canonical(seq)), self.dir_cal["long" if long else "court"])
        aspect = None
        if self.aspects:
            from src.scorers import canonical
            pa, k = self.aspect_p(canonical(seq), bool(spans and len(spans) > 1))
            if pa is not None:
                # deux tests (ensemble du geste, pire aspect) : correction de Bonferroni
                aspect = k if pa < p else None
                p = min(1.0, 2 * min(p, pa))
        # avec n references, la plus petite p-valeur possible est 1 / (n + 1) : avec 18 signeurs
        # webcam (1/19 = 0,053), « faute » a 0,05 etait IMPOSSIBLE pour un geste court. Faute si
        # le geste est plus loin que TOUS les natifs (fausse faute <= 1 / (n + 1), ici 5,3 %).
        n_cal = len(self.cal_long) if spans and len(spans) > 1 else len(self.cal)
        if direction is not None or (self.directional and getattr(self, "dir_cal", None)):
            n_cal = len(self.dir_cal["long" if spans and len(spans) > 1 else "court"]["m"])
        if p <= max(self.alpha / 2, 1.0 / (n_cal + 1) + 1e-9):
            statut = "faute"
        elif p <= 2 * self.alpha:
            statut = "incertain"
        else:
            statut = "conforme"
        return {"statut": statut, "p": p, "note": note, "raisons": [],
                "passage": worst, "n_passages": len(spans) if spans else 1, "aspect": aspect,
                "direction": direction}
