"""Logique de l'interface (app.py), sans Streamlit : testable avec pytest.

Le coach utilise :
  - le scoreur v3 (src/manifold.py, FingerManifoldScorer) ;
  - le verdict fiable (src/reliability.py) : conforme / incertain / faute / abstention.
Pour chaque signe, 20 % des natifs sont mis de cote : ils ne servent pas a construire le
coach, on peut donc les lui montrer comme des gestes 'inconnus' (et les abimer).
"""
import pathlib, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.scorers import canonical
from src.manifold import FingerManifoldScorer, COMPONENTS
from src.reliability import ReliableCoach
from src.preprocessing import with_location, load_hand_and_location, OTHER_REST
from src.compare import dtw
from src.benchmark import away_sign
from src import degradations as dg

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"

# fautes et nuisances proposees dans l'interface : nom -> (libelle, unite affichee)
FAULTS = {
    "flexion_index": "Index trop plié", "flexion_majeur": "Majeur trop plié",
    "flexion_pouce": "Pouce trop plié", "rotation_main": "Main tournée",
    "tremblement": "Tremblement", "geste_trop_petit": "Geste trop petit",
    "hesitation": "Hésitation (arrêt au milieu)", "inacheve": "Geste inachevé (fin coupée)",
    "vitesse": "Plus lent / plus rapide (pas une faute)", "camera_penchee": "Caméra penchée (pas une faute)",
    "echelle": "Main plus près / plus loin (pas une faute)", "bruit_capteur": "Bruit du capteur",
}
COMPONENT_LABELS = {"forme": "Forme de la main", "faute_locale": "Pire détail (doigt / angle)",
                    "rythme": "Rythme (hésitation)", "completude": "Geste complet",
                    "amplitude": "Ampleur du mouvement"}
VERDICTS = {
    "conforme": ("✅ Geste conforme", "success",
                 "Il ressemble à ce que font les signeurs natifs."),
    "incertain": ("🟡 Incertain", "warning",
                  "Le geste est un peu inhabituel, sans que le coach puisse affirmer une faute. Refaites-le."),
    "faute": ("❌ Faute probable", "error",
              "Le geste sort nettement de ce que font les natifs (un bon geste n'est classé ainsi "
              "qu'au plus 5 fois sur 100)."),
    "abstention": ("⚪ Le coach ne note pas", "info",
                   "La vidéo ne permet pas de juger de façon fiable."),
}


def list_signs(citizen=False, min_videos=15):
    """Signes connus : ceux de data/processed (clips Kaggle) ; avec citizen=True, aussi ceux qui
    n'existent que dans ASL Citizen (data/asl_citizen), s'ils ont au moins `min_videos` videos
    de signeurs train/val (assez pour servir de modeles au juge)."""
    out = {p.stem for p in DATA.glob("*.npz") if not p.stem.endswith(("_loc", "_face", "_other"))}
    if citizen and CITIZEN.exists():
        for d in CITIZEN.iterdir():
            if d.is_dir() and d.name not in out:
                n = sum(f.name.split("__")[0] in CITIZEN_REF_SPLITS for f in d.glob("*.npy"))
                if n >= min_videos:
                    out.add(d.name)
    return sorted(out)


def load_sign(sign, use_loc=True):
    npz = np.load(DATA / f"{sign}.npz")
    data = {k: npz[k] for k in npz}
    loc_file = DATA / f"{sign}_loc.npz"
    if use_loc and loc_file.exists():
        loc = np.load(loc_file)
        data = {k: with_location(v, loc[k]) for k, v in data.items()}
    return {k: canonical(v) for k, v in data.items()}


def load_sign_for_recognition(sign, two_hands=False):
    """Sequences (T, 24, 3) : main + poignet / epaules + pouce et index / bouche, si
    data/processed/<signe>_face.npz existe (build_signs.py recent) ; sinon (T, 22, 3).
    two_hands : + poignet et index de l'autre main (T, 26, 3), depuis <signe>_other.npz."""
    face_file = DATA / f"{sign}_face.npz"
    data = load_sign(sign, True)
    if not face_file.exists():
        return data
    fc = np.load(face_file)
    oth = np.load(DATA / f"{sign}_other.npz") if two_hands else None
    out = {}
    for k, v in data.items():
        f = np.nan_to_num(fc[k]) if k in fc else np.zeros((len(v), 4), np.float32)
        if two_hands:
            o = oth[k] if k in oth else np.tile(np.array(OTHER_REST * 2, np.float32), (len(v), 1))
            f = np.concatenate([f, o], 1)
        k2 = f.shape[1] // 2
        extra = np.zeros((len(v), k2, 3), np.float32)
        extra[:, :, :2] = f.reshape(len(v), k2, 2)
        out[k] = np.concatenate([v, extra], 1)
    return out


def has_two_hands(sign):
    return (DATA / f"{sign}_other.npz").exists()


def recognition_format(rec):
    """Format des sequences attendu par la reconnaissance : 'deux_mains' (26 points) ou 'visage' (24)."""
    return "deux_mains" if rec is not None and rec.n_points >= 26 else "visage"


DIRECTIONAL = False   # tests orientes (trop petit, doigt trop plie...) : en mesure
SHORT_FOLDS = "loo"   # calibration des gestes courts : un natif a la fois (mesure : docs/RELIABILITY.md)
CITIZEN = ROOT / "data/asl_citizen"       # videos webcam ASL Citizen extraites (scripts/asl_citizen.py)
CITIZEN_REF_SPLITS = ("train", "val")      # les signeurs « test » ne servent jamais de modele


def load_citizen(sign, splits=CITIZEN_REF_SPLITS, use_loc=True, root=None):
    """Videos webcam d'un signe, pretes pour le coach : {nom: sequence (T, 22 ou 21, 3)}.
    La main immobile avant et apres le signe est retiree (comme pour une video perso)."""
    from src.features import active_span
    d = pathlib.Path(root or CITIZEN) / sign
    out = {}
    for f in sorted(d.glob("*.npy")) if d.exists() else []:
        if f.name.split("__")[0] not in splits:
            continue
        s = np.load(f)[:, :22 if use_loc else 21]
        if len(s) > 30:
            a, b = active_span(s)
            s = s[a:b]
        if len(s) >= 6:
            out["citizen_" + f.stem] = canonical(s)
    return out


def build_coach(sign, use_loc=True, max_refs=80, seed=0, citizen="seul", aspects=False, short_folds=SHORT_FOLDS,
                directional=DIRECTIONAL):
    """Construit le coach d'un signe. Retourne dict(coach, demo, n_refs, n_citizen, loc).
    citizen : 'non' (clips Kaggle seulement), 'mixte' (Kaggle + signeurs webcam ASL Citizen
    train/val, s'ils ont ete extraits), 'seul' (signeurs webcam seulement, s'il y en a au moins
    15 ; sinon Kaggle + ceux qu'il y a). Defaut 'seul' : mesure sur 1 035 videos webcam de
    signeurs jamais vus (docs/RELIABILITY.md) : fausses fautes 11,2 % (non) -> 2,8 % (seul),
    vraies fautes aussi bien ou mieux detectees, sauf l'hesitation (100 -> 94 %)."""
    if not (DATA / f"{sign}.npz").exists():           # signe present seulement dans ASL Citizen
        cit = load_citizen(sign, use_loc=use_loc)
        coach = ReliableCoach(FingerManifoldScorer(), aspects=aspects, short_folds=short_folds,
                          directional=directional).fit(cit)
        return dict(coach=coach, demo={}, n_refs=len(cit), n_citizen=len(cit), source="webcam", loc=use_loc)
    use_loc = use_loc and (DATA / f"{sign}_loc.npz").exists()
    data = load_sign(sign, use_loc)
    keys = list(np.random.default_rng(seed).permutation(list(data)))
    n_demo = max(3, len(keys) // 5)
    demo = {k: data[k] for k in keys[:n_demo]}
    refs = {k: data[k] for k in keys[n_demo:n_demo + max_refs]}
    cit = load_citizen(sign, use_loc=use_loc) if citizen != "non" else {}
    if citizen == "seul" and len(cit) >= 15:
        refs, source = cit, "webcam"
    else:
        refs.update(cit)
        source = "kaggle+webcam" if cit else "kaggle"
    coach = ReliableCoach(FingerManifoldScorer(), aspects=aspects, short_folds=short_folds,
                          directional=directional).fit(refs)
    return dict(coach=coach, demo=demo, n_refs=len(refs), n_citizen=len(cit), source=source,
                loc=use_loc)


def degrade(seq, name, severity, refs, rng=0):
    """Abime un geste (faute ou nuisance du banc). Les flexions partent 'loin de la norme'."""
    fn, kw, *_ = dg.CATALOG[name]
    kw = dict(kw)
    if fn is dg.finger_flexion:
        kw["sign"] = away_sign(seq, refs, kw["finger"])
    return fn(seq, severity, rng, **kw)


def severities(name):
    fn, kw, sevs, kind, unit = dg.CATALOG[name]
    return [s for s in sevs if s not in (0, 1)] or sevs, unit


def judge(coach, seq):
    """Verdict + explications, pret a afficher."""
    r = coach.judge(seq)
    out = dict(r)
    title, level, text = VERDICTS[r["statut"]]
    out.update(titre=title, niveau=level, texte=text)
    if r["statut"] == "abstention":
        return out
    s = coach.scorer
    # partie a expliquer : le passage le MOINS reussi si tout le geste a ete juge par passages,
    # sinon la partie jugee (pauses retirees)
    a, b = r.get("passage") or s.window(seq)
    part = seq[a:b]
    out["partie"] = (a, b)
    out["fenetre"] = (a, b, len(seq)) if (b - a) < len(seq) else None
    out["n_passages"] = r.get("n_passages", 1)
    out["a_corriger"], out["legers"] = split_tips(s.explain(part, top=4))
    out["duree_type"] = s.median_len
    out["doigts"] = {n: z for n, (z, _) in s.finger_report(part).items()}
    out["composantes"] = {COMPONENT_LABELS[k]: v for k, v in s.components_z(part).items()}
    # part des natifs dont le geste est encore plus eloigne de la norme : 1 - p conforme environ
    out["natifs_plus_loin"] = float(r["p"])
    return out


def seq_from_parquet(path, use_loc=True):
    """Parquet (Kaggle ou video perso) -> sequence prete pour le coach, et emplacement connu ?"""
    import pandas as pd
    from src.video import merge_single_hand_labels
    df = pd.read_parquet(path)
    fixed = merge_single_hand_labels(df)
    if not fixed.type.equals(df.type):           # etiquettes gauche/droite instables : corrigees
        path = pathlib.Path(str(path)).with_name(pathlib.Path(str(path)).stem + "_main_unique.parquet")
        fixed.to_parquet(path)
    hand, loc, fc, oth, _ = load_hand_and_location(path, face=True, other=True)
    has_loc = bool(np.isfinite(loc).all()) and len(loc) > 0
    if use_loc == "deux_mains" and has_loc:      # experience : + poignet et index de l'autre main (26 points)
        return canonical(with_location(hand, np.concatenate([loc, np.nan_to_num(fc), oth], 1))), has_loc
    if use_loc == "visage" and has_loc:          # pour la reconnaissance : 24 points
        return canonical(with_location(hand, np.concatenate([loc, np.nan_to_num(fc)], 1))), has_loc
    seq = with_location(hand, loc) if (use_loc and has_loc) else hand
    return canonical(seq), has_loc


def detection_gaps(path):
    """Images ou la main n'a PAS ete detectee, entre la premiere et la derniere detection.
    Le coach colle les images detectees bout a bout : un grand trou au milieu (main cachee par un
    objet, sortie du cadre) fait juger un geste qui n'a jamais eu lieu.
    Retourne (plus long trou en images, debut du trou, fin du trou)."""
    import pandas as pd
    df = pd.read_parquet(path)
    hands = _main_hand_rows(df)
    frames = np.sort(hands.frame.unique())
    if len(frames) < 2:
        return 0, None, None
    d = np.diff(frames)
    k = int(np.argmax(d))
    return int(d[k] - 1), int(frames[k] + 1), int(frames[k + 1] - 1)


def _main_hand_rows(df):
    """Lignes de la main principale (detectee).
    Avec deux mains suivies (video_to_dataframe(num_hands=2)), seule la plus presente compte :
    l'autre main ne doit pas combler un trou de la main qui signe."""
    hands = df[df.type.isin(["left_hand", "right_hand"])].dropna(subset=["x"])
    if hands.groupby("frame").type.nunique().max() > 1:
        hands = hands[hands.type == hands.type.value_counts().idxmax()]
    return hands


def keep_main_segment(path, gap_thr, ratio=1 / 3):
    """Decoupe les images ou la main est detectee en segments separes par des trous de plus de
    `gap_thr` images. Le plus long est le signe. Les autres, s'ils sont courts (moins de `ratio`
    fois le principal), sont de la preparation (main vue un instant en reglant le telephone) :
    on les ignore. Sinon, deux vrais morceaux de geste sont separes par un trou : on ne note pas.
    Retourne (chemin a utiliser, None) ou (None, (trou, debut, fin)) pour refuser."""
    import pandas as pd
    df = pd.read_parquet(path)
    hands = _main_hand_rows(df)
    frames = np.sort(hands.frame.unique())
    if len(frames) < 2:
        return path, None
    cut = np.where(np.diff(frames) - 1 > gap_thr)[0]
    segs = np.split(frames, cut + 1)
    main = max(range(len(segs)), key=lambda i: len(segs[i]))
    others = [g for i, g in enumerate(segs) if i != main]
    if not others:
        return path, None
    if any(len(g) >= ratio * len(segs[main]) for g in others):
        k = int(np.argmax(np.diff(frames)))
        return None, (int(frames[k + 1] - frames[k] - 1), int(frames[k] + 1), int(frames[k + 1] - 1))
    a, b = int(segs[main][0]), int(segs[main][-1])
    out = pathlib.Path(str(path)).with_name(pathlib.Path(str(path)).stem + "_signe.parquet")
    df[(df.frame >= a) & (df.frame <= b)].to_parquet(out)
    return out, (sum(len(g) for g in others), a, b)


def judged_part(coach, seq):
    """La partie de la sequence que le coach a reellement jugee (pauses retirees)."""
    a, b = coach.scorer.window(seq)
    return seq[a:b]


def nearest_native(coach, seq):
    """Le geste natif le plus proche de la partie jugee (pour le dessin)."""
    refs = coach.scorer.refs
    s = judged_part(coach, seq)[:, :21]
    k = min(refs, key=lambda k: dtw(s, refs[k][:, :21])[0])
    return refs[k]


BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def _frame(p):
    """Une image de la main, poignet au centre, a la taille de la paume (comme le fait le coach)."""
    p = p[:21, :2] - p[0, :2]
    return p / (np.linalg.norm(p[9]) + 1e-9)


def hand_figure(seq, ref, coach=None):
    """Main testee (rouge) et natif proche (bleu) au debut, au milieu et a la fin de la partie
    JUGEE, les deux gestes etant alignes dans le temps (DTW). L'orientation est conservee :
    une main tournee differemment est une vraie difference."""
    s = judged_part(coach, seq) if coach is not None else seq
    _, path = dtw(s[:, :21], ref[:, :21])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    for ax, (name, t) in zip(axes, [("début", 0.0), ("milieu", 0.5), ("fin", 1.0)]):
        i, j = path[int(round(t * (len(path) - 1)))]
        for p, color, label in [(_frame(ref[j]), "tab:blue", "natif proche"), (_frame(s[i]), "tab:red", "geste testé")]:
            for a, b in BONES:
                ax.plot(p[[a, b], 0], p[[a, b], 1], color=color, lw=2, alpha=.8)
            ax.scatter(p[:, 0], p[:, 1], c=color, s=10, label=label)
        ax.invert_yaxis(); ax.set_aspect("equal"); ax.set_title(name)
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    return fig


def bar_figure(values, title, threshold=2.0):
    """Barres horizontales en 'sigma' : 0 = typique, au-dela de 2 = inhabituel."""
    names, vals = list(values), np.array(list(values.values()))
    fig, ax = plt.subplots(figsize=(5, 0.45 * len(names) + 0.8))
    colors = ["tab:red" if v > threshold else "tab:orange" if v > 1 else "tab:green" for v in vals]
    ax.barh(names, vals, color=colors)
    ax.axvline(threshold, color="gray", ls="--", lw=1)
    ax.invert_yaxis(); ax.set_title(title, fontsize=10)
    ax.set_xlabel("écart à la normale (0 = typique, > 2 = inhabituel)", fontsize=8)
    fig.tight_layout()
    return fig


# ---- conseils lisibles ----
_ACCENTS = [("plie", "plié"), ("debut", "début"), ("ecart", "écart"), ("ecartes", "écartés"),
            ("serres", "serrés"), ("incline", "incliné"), ("tournee", "tournée"), ("hesitation", "hésitation"),
            ("arret", "arrêt"), ("differente", "différente"), ("chez", "chez"), ("normale", "normale"), ("laterale", "latérale"),
            ("exterieur", "extérieur")]
SEUIL = 2.0      # au-dela de 2 ecarts-types : inhabituel


def _fr(t):
    for a, b in _ACCENTS:
        t = re.sub(rf"\b{a}\b", b, t)
    return t


def split_tips(tips):
    """Separe les conseils en (a corriger : ecart > 2, legers : ecart <= 2) et les rend lisibles :
    '(1.5 sigma)' devient 'écart 1,5 (normal jusqu'à 2)'."""
    strong, light = [], []
    for t in tips:
        m = re.search(r"([\d.]+) sigma\)", t)
        z = float(m.group(1)) if m else 0.0
        text = _fr(re.sub(r"\s*\(inhabituel pour ce doigt : ", " (", t))
        text = re.sub(r"\(?([\d.]+) sigma\)", lambda m: f"(écart {m.group(1).replace('.', ',')} ; normal jusqu'à 2)", text)
        (strong if z > SEUIL else light).append(text[0].upper() + text[1:])
    return strong, light


# ---------------- reconnaissance automatique du signe ----------------
RECOGNIZER_FILE = ROOT / "models/reconnaissance.pt"
PERSO_MODEL = ROOT / "models/reconnaissance_perso.pt"
PERSO_DIR = ROOT / "data/perso"          # videos confirmees par l'utilisateur (data/ : jamais sur git)


def load_recognizer(path=None):
    """Le reconnaisseur : le modele adapte a l'utilisateur (scripts/adapt_recognizer.py) s'il
    existe et est plus recent que le modele de base, sinon le modele de base
    (scripts/train_recognizer.py). None s'il n'existe pas encore ou si torch manque."""
    if path is None:
        path = RECOGNIZER_FILE
        if PERSO_MODEL.exists() and (not path.exists() or PERSO_MODEL.stat().st_mtime > path.stat().st_mtime):
            path = PERSO_MODEL
    path = pathlib.Path(path)
    if not path.exists():
        return None
    try:
        from src.recognizer import Recognizer
    except ImportError:
        return None
    return Recognizer.load(path)


def recognize(rec, seq, top=3):
    """Propose les signes les plus probables pour une sequence (T, 22, 3).
    -> dict(top=[(signe, proba)], sur=bool). sur=False : le meilleur signe est sous le seuil
    (signe inconnu, ambigu ou video atypique) ; l'interface le dit et laisse choisir."""
    if rec is None or seq.shape[1] < rec.n_points:   # emplacement (epaules) necessaire
        return None
    best, sure = rec.predict(seq, top=top)
    return dict(top=[(s, float(p)) for s, p in best], sur=bool(sure), seuil=float(rec.threshold))


CITIZEN2 = ROOT / "data/asl_citizen_2mains"   # videos webcam extraites avec les deux mains (26 points)


def build_other_hand(sign, splits=CITIZEN_REF_SPLITS):
    """Juge de l'autre main pour un signe (docs/RELIABILITY.md), d'apres les signeurs webcam
    train/val extraits avec les deux mains. None si pas assez de references ou si le signe se
    fait a une main chez les natifs."""
    from src.other_hand import OtherHandJudge2
    d = CITIZEN2 / sign
    refs = [np.load(f) for f in sorted(d.glob("*.npy")) if f.name.split("__")[0] in splits] if d.exists() else []
    refs = [r for r in refs if r.shape[1] >= 26 and len(r) >= 6]
    if len(refs) < 10:
        return None
    j = OtherHandJudge2().fit(refs)
    return j if j.active else None


_RANK = {"conforme": 0, "incertain": 1, "faute": 2}


def overall_verdict(main, other=None, recognized=None, chosen=None):
    """Verdict d'ensemble affiche en premier : le pire de la main principale et de l'autre main ;
    et si la reconnaissance est SURE d'un autre signe que celui juge, au moins « incertain »
    (pas « faute » : quand elle est sure, la reconnaissance se trompe encore ~1 fois sur 10).
    -> (statut, raisons)."""
    st, why = main["statut"], []
    if st == "abstention":
        return st, why
    if other is not None and other.get("statut") in ("incertain", "faute"):
        if _RANK[other["statut"]] > _RANK[st]:
            st = other["statut"]
        why.append("autre main : " + (other["conseils"][0] if other.get("conseils") else "inhabituelle"))
    if recognized and chosen and recognized != chosen:
        if _RANK[st] < 1:
            st = "incertain"
        why.append(f"le coach reconnaît plutôt « {recognized} » : ce geste ressemble peu à « {chosen} »")
    return st, why


TEST_PREFIX = "citizen_test__"     # videos copiees par asl_citizen.py --copier-test


def is_test_video(name):
    """Video d'un signeur de test ASL Citizen (copiee pour essayer l'application) : on ne la garde
    jamais comme video perso (adaptation a un autre signeur, mesure faussee)."""
    return pathlib.Path(str(name)).name.startswith(TEST_PREFIX)


def video_id(seq):
    """Identifiant d'une video (empreinte de ses points) : la meme video garde le meme nom."""
    import hashlib
    return hashlib.sha1(np.ascontiguousarray(seq, np.float32).tobytes()).hexdigest()[:12]


def perso_label(seq, root=None):
    """Signe sous lequel cette video est deja enregistree, ou None."""
    root = pathlib.Path(root or PERSO_DIR)
    hits = list(root.glob(f"*/{video_id(seq)}.npy")) if root.exists() else []
    return hits[0].parent.name if hits else None


def save_perso(sign, seq, root=None):
    """Garde une video confirmee (sequence de reconnaissance, 24 points) dans
    data/perso/<signe>/<empreinte>.npy. Une meme video n'est gardee qu'une fois : l'enregistrer
    sous un autre signe REMPLACE l'ancienne etiquette (correction d'une erreur)."""
    root = pathlib.Path(root or PERSO_DIR)
    vid = video_id(seq)
    for old in root.glob(f"*/{vid}.npy") if root.exists() else []:
        old.unlink()
        if not any(old.parent.iterdir()):
            old.parent.rmdir()
    d = root / sign
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{vid}.npy"
    np.save(f, np.asarray(seq, np.float32))
    return f


def list_perso(root=None):
    """{signe: [sequences]} des videos confirmees."""
    root = pathlib.Path(root or PERSO_DIR)
    if not root.exists():
        return {}
    out, seen = {}, set()
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        for f in sorted(d.glob("*.npy")):
            a = np.load(f)
            vid = video_id(a)                    # meme video enregistree deux fois : comptee une fois
            if vid not in seen:
                seen.add(vid); out.setdefault(d.name, []).append(a)
    return out


def adapt_recognizer(per_sign=40, epochs=10, log=print):
    """Adapte le modele de base aux videos confirmees, en rejouant `per_sign` natifs par signe.
    Sauve models/reconnaissance_perso.pt. Retourne le nombre de videos perso utilisees."""
    from src.recognizer import Recognizer
    base = Recognizer.load(RECOGNIZER_FILE)
    perso = list_perso()
    rng = np.random.default_rng(0)
    natives = {}
    for s in base.signs:
        if (DATA / f"{s}.npz").exists():
            v = list(load_sign_for_recognition(s, two_hands=base.n_points >= 26 and has_two_hands(s)).values())
            natives[s] = [v[i] for i in rng.permutation(len(v))[:per_sign]]
    rec = base.adapt(perso, natives, epochs=epochs, log=log)
    rec.save(PERSO_MODEL)
    return rec.n_perso
