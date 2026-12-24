"""ASL Citizen (Microsoft) : vraies videos webcam de 52 signeurs, pour MESURER et ENTRAINER
la reconnaissance sur des videos comme celles de l'utilisateur (geste complet, main qui monte
et redescend), sans avoir a se filmer.

Licence Microsoft Research : usage non commercial de recherche, pas de redistribution. Les
videos et les points extraits restent sur le PC (data/ n'est jamais sur git).
Telechargement (par l'utilisateur, qui accepte la licence) :
  https://www.microsoft.com/en-us/download/details.aspx?id=105253  (ASL_Citizen.zip, 42,8 Go)

Usage :
  python scripts/asl_citizen.py --zip ~/asl_citizen/ASL_Citizen.zip --inspecter
        # montre les fichiers de decoupage et les signes en commun avec data/processed
  python scripts/asl_citizen.py --zip ~/asl_citizen/ASL_Citizen.zip --extraire
        # lit seulement les videos de nos signes (sans tout decompresser) -> data/asl_citizen/
        # long (MediaPipe image par image) ; relancer reprend la ou on s'etait arrete
  python scripts/asl_citizen.py --mesurer
        # precision de la reconnaissance sur les signeurs du decoupage « test »
Ensuite : python scripts/train_recognizer.py --citizen   (ajoute les signeurs « train »)
"""
import argparse, csv, io, json, pathlib, re, sys, tempfile, time, zipfile
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np

OUT = ROOT / "data/asl_citizen"
OUT2 = ROOT / "data/asl_citizen_2mains"      # experience deux mains (experience_deux_mains.py --citizen)
# signes de l'experience deux mains : les paires les plus confondues + des signes a deux mains
SIGNES_2MAINS = ("alarm,brown,calltty,closet,cigarette,recording,find,boxing,make,creditcard,pen,"
                 "each,chase,egypt,up,brave,health,lighter,which,home,kiss,hear,ear,listen,"
                 "duck,goose,pretend,mouse,penny,think,talk,cat")


def norm_gloss(g):
    """'DRINK1' -> 'drink', 'Thank You' -> 'thankyou' : pour comparer aux noms Kaggle."""
    return re.sub(r"[^a-z]", "", re.sub(r"\d+$", "", g.strip().lower()))


def read_splits(z):
    """Lit les CSV de decoupage du zip -> liste de dict(split, video, gloss, participant)."""
    rows = []
    for name in z.namelist():
        if not name.lower().endswith(".csv"):
            continue
        split = pathlib.Path(name).stem.lower()
        with z.open(name) as f:
            r = csv.DictReader(io.TextIOWrapper(f, "utf-8-sig"))
            cols = {c.lower(): c for c in (r.fieldnames or [])}
            vid = next((cols[c] for c in cols if "video" in c or "file" in c), None)
            glo = next((cols[c] for c in cols if "gloss" in c), None)
            par = next((cols[c] for c in cols if "participant" in c or "user" in c), None)
            if not (vid and glo):
                continue
            for row in r:
                rows.append(dict(split=split, video=row[vid], gloss=row[glo],
                                 participant=row.get(par, "") if par else ""))
    return rows


# noms ASL Citizen (normalises) -> nos noms Kaggle, quand ils different. A completer avec --chercher.
ALIASES = {"eyes": "eye", "lookat": "look", "mother": "mom", "sshh": "shhh",
           "nut": "nuts", "eat": "food"}   # meme signe en ASL
# (awake : signe Kaggle a part entiere, deja trouve tel quel ; une correspondance ne doit jamais
#  detourner un nom qui existe deja chez nous)
# volontairement absents : glass (3 variantes, laquelle = glasswindow ?), sleep (sleepy est
# un autre signe), toothbrush (tooth est un autre signe) ; pas d'equivalent : alligator, goose,
# nap, pajamas


def match(rows, signs):
    """Garde les lignes dont le signe (normalise) est un des notres -> ajoute 'sign'."""
    by = {norm_gloss(s): s for s in signs}
    for a, s in ALIASES.items():
        if s in signs:
            by.setdefault(a, s)
    out = []
    for r in rows:
        s = by.get(norm_gloss(r["gloss"]))
        if s:
            out.append(dict(r, sign=s))
    return out


def extra_signs(rows, signs, n):
    """Les n signes ASL Citizen les plus fournis qui ne sont pas deja chez nous. On ecarte les
    noms qui regroupent plusieurs variantes (GLASS1, GLASS2... : des signes differents) et ceux
    deja couverts par une correspondance."""
    from collections import Counter, defaultdict
    have = {norm_gloss(s) for s in signs} | set(ALIASES)
    raw = defaultdict(set)
    for r in rows:
        raw[norm_gloss(r["gloss"])].add(r["gloss"].strip().upper())
    count = Counter(norm_gloss(r["gloss"]) for r in rows)
    ok = [g for g, _ in count.most_common() if g and g not in have and len(raw[g]) == 1]
    return ok[:n]


def find_member(z, video, index={}):
    if not index:
        for n in z.namelist():
            index[pathlib.Path(n).name] = n
    return index.get(pathlib.Path(video).name)


def extract(zip_path, signs, log=print, limit=None, add=0, two_hands=False):
    """Points de chaque video de nos signes -> data/asl_citizen/<signe>/<split>__<video>.npy
    (sequence de reconnaissance, 24 points). Reprend la ou on s'etait arrete.
    two_hands : experience, l'autre main est suivie aussi -> data/asl_citizen_2mains/ (26 points)."""
    out = OUT2 if two_hands else OUT
    from src.video import video_to_dataframe
    from src import app_logic as al
    with zipfile.ZipFile(pathlib.Path(zip_path).expanduser()) as z:
        all_rows = read_splits(z)
        if add:
            new = extra_signs(all_rows, signs, add)
            log(f"+ {len(new)} signes presents seulement dans ASL Citizen : {', '.join(new[:12])}...")
            signs = list(signs) + new
        rows = match(all_rows, signs)
        if limit:
            rows = rows[:limit]
        done_file = out / "_faits.jsonl"; out.mkdir(parents=True, exist_ok=True)
        done = set()
        if done_file.exists():
            done = {json.loads(l)["video"] for l in done_file.read_text().splitlines() if l.strip()}
        todo = [r for r in rows if r["video"] not in done]
        log(f"{len(rows)} videos de nos signes, {len(done)} deja faites, {len(todo)} a faire")
        t0 = time.time()
        tmp = pathlib.Path(tempfile.mkdtemp())
        for i, r in enumerate(todo):
            status = "ok"
            member = find_member(z, r["video"])
            if member is None:
                status = "absente du zip"
            else:
                mp4 = tmp / pathlib.Path(member).name
                mp4.write_bytes(z.read(member))
                try:
                    df, n, with_hand = video_to_dataframe(mp4, num_hands=2 if two_hands else 1)
                    pq = mp4.with_suffix(".parquet"); df.to_parquet(pq)
                    kept, info = al.keep_main_segment(pq, 10) if with_hand else (None, None)
                    if kept is None:
                        status = "main absente ou coupee"
                    else:
                        seq, has_loc = al.seq_from_parquet(kept, use_loc="deux_mains" if two_hands else "visage")
                        if not has_loc or len(seq) < 6:
                            status = "epaules absentes"
                        else:
                            d = out / r["sign"]; d.mkdir(exist_ok=True)
                            np.save(d / f"{r['split']}__{r['participant']}__{pathlib.Path(member).stem}.npy", seq)
                except Exception as e:                       # video illisible : on note et on continue
                    status = f"erreur {type(e).__name__}"
                for f in tmp.iterdir():
                    f.unlink()
            with done_file.open("a") as f:
                f.write(json.dumps(dict(video=r["video"], sign=r["sign"], status=status)) + "\n")
            if (i + 1) % 25 == 0 or i + 1 == len(todo):
                el = time.time() - t0
                log(f"  {i + 1}/{len(todo)} videos, {el / 60:.0f} min ecoulees, "
                    f"reste ~{el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min")


def copy_test_videos(zip_path, signs, dest, per_sign=1, seed=0):
    """Copie quelques videos de signeurs de TEST (jamais vus a l'entrainement) pour essayer
    l'application : <dest>/citizen_test__<signe>__<signeur>.mp4. Reste sur le PC (licence :
    pas de redistribution). Retourne la liste des fichiers copies."""
    from src.app_logic import TEST_PREFIX
    dest = pathlib.Path(dest).expanduser(); dest.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    out = []
    with zipfile.ZipFile(pathlib.Path(zip_path).expanduser()) as z:
        rows = [r for r in match(read_splits(z), signs) if r["split"] == "test"]
        for s in signs:
            mine = [r for r in rows if r["sign"] == s]
            for i in rng.permutation(len(mine))[:per_sign]:
                r = mine[i]
                member = find_member(z, r["video"])
                if member is None:
                    continue
                f = dest / f"{TEST_PREFIX}{s}__{r['participant']}__{pathlib.Path(member).stem}{pathlib.Path(member).suffix}"
                f.write_bytes(z.read(member))
                out.append(f)
    return out


def load(split=None, root=OUT):
    """{signe: [sequences]} des videos extraites, d'un decoupage ('train', 'val', 'test') ou de tous."""
    root = pathlib.Path(root)
    out = {}
    if not root.exists():
        return out
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        seqs = [np.load(f) for f in sorted(d.glob("*.npy")) if split is None or f.name.split("__")[0] == split]
        if seqs:
            out[d.name] = seqs
    return out


def measure(rec, data, log=print, predict=None):
    """Precision de la reconnaissance sur {signe: [sequences]} -> (top1, top3, n, par signe)."""
    from src.recognizer import SYNONYMS
    per, t1, t3, n = {}, 0, 0, 0
    measure.confusions = {}
    measure.conf = []                       # (proba du 1er signe, bon signe ?) : hesitations de l'application
    for s, seqs in data.items():
        target = SYNONYMS.get(s, s) if SYNONYMS.get(s, s) in rec.signs else s
        if target not in rec.signs:
            continue
        ok = 0
        for g in seqs:
            pred, _ = (predict or rec.predict)(g)
            names = [p for p, _ in pred]
            measure.conf.append((pred[0][1], names[0] == target))
            n += 1; ok += names[0] == target; t1 += names[0] == target; t3 += target in names
            if names[0] != target:
                measure.confusions[(s, names[0])] = measure.confusions.get((s, names[0]), 0) + 1
        per[s] = (ok, len(seqs))
    return 100 * t1 / max(n, 1), 100 * t3 / max(n, 1), n, per


if __name__ == "__main__":
    from src.app_logic import list_signs
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="~/asl_citizen/ASL_Citizen.zip")
    ap.add_argument("--inspecter", action="store_true")
    ap.add_argument("--extraire", action="store_true")
    ap.add_argument("--chercher", default="", help="mots separes par des virgules : glosses qui les contiennent")
    ap.add_argument("--limite", type=int, default=None, help="seulement N videos (essai)")
    ap.add_argument("--ajouter", type=int, default=0,
                    help="ajoute les N signes ASL Citizen les plus fournis qui ne sont pas chez nous")
    ap.add_argument("--deux-mains", action="store_true",
                    help="experience : extrait aussi l'autre main, pour quelques signes (--signes) -> data/asl_citizen_2mains")
    ap.add_argument("--tous", action="store_true",
                    help="avec --deux-mains : tous les signes deja extraits dans data/asl_citizen (reprend les videos deja faites)")
    ap.add_argument("--signes", default="", help="signes separes par des virgules (defaut avec --deux-mains : paires confondues)")
    ap.add_argument("--copier-test", default="",
                    help="signes separes par des virgules : copie une video de signeur de test par signe (--vers)")
    ap.add_argument("--vers", default="/mnt/c/Users/user/Videos/gesture_coach_test")
    ap.add_argument("--mesurer", action="store_true")
    ap.add_argument("--voisins", type=float, default=0.0,
                    help="avec --mesurer : compare aussi le modele + vote des plus proches videos d'entrainement (poids, ex. 0.3)")
    ap.add_argument("--modele", default="", help="avec --mesurer : un autre modele (ex. models/reconnaissance_198signes_equilibre.pt)")
    ap.add_argument("--decoupage", default="test", help="test, val, train ou tout")
    args = ap.parse_args()
    signs = list_signs()
    if args.inspecter:
        with zipfile.ZipFile(pathlib.Path(args.zip).expanduser()) as z:
            rows = read_splits(z)
            print(f"{len(z.namelist())} fichiers dans le zip, {len(rows)} lignes de decoupage")
            print("decoupages :", {s: sum(r['split'] == s for r in rows) for s in sorted({r['split'] for r in rows})})
            m = match(rows, signs)
            found = sorted({r["sign"] for r in m})
            print(f"{len(found)}/{len(signs)} de nos signes trouves, {len(m)} videos")
            print("absents :", ", ".join(s for s in signs if s not in found) or "aucun")
            print("exemple de lignes :", rows[:2])
            from collections import Counter
            c = Counter(norm_gloss(r["gloss"]) for r in rows)
            print(f"videos par signe ASL Citizen : mediane {int(np.median(list(c.values())))}, "
                  f"{sum(v >= 25 for v in c.values())} signes avec au moins 25 videos")
    if args.chercher:
        with zipfile.ZipFile(pathlib.Path(args.zip).expanduser()) as z:
            glosses = sorted({r["gloss"] for r in read_splits(z)})
        for w in args.chercher.split(","):
            hits = [g for g in glosses if w.strip().lower() in norm_gloss(g)]
            print(f"{w.strip():12s} -> {', '.join(hits[:15]) or '(rien)'}")
    kaggle_signs = list(signs)
    if args.deux_mains and args.tous:
        signs = sorted(p.name for p in OUT.iterdir() if p.is_dir())
    elif args.signes or (args.deux_mains and args.extraire):
        signs = [x.strip() for x in (args.signes or SIGNES_2MAINS).split(",") if x.strip()]
    if args.copier_test:
        names = [x.strip() for x in args.copier_test.split(",") if x.strip()]
        files = copy_test_videos(args.zip, names, args.vers)
        for f in files:
            print(f"  {f}")
        missing = set(names) - {f.name.split("__")[1] for f in files}
        print(f"{len(files)} videos copiees dans {args.vers}" + (f" ; introuvables : {', '.join(sorted(missing))}" if missing else ""))
    if args.extraire:
        extract(args.zip, signs, limit=args.limite, add=args.ajouter, two_hands=args.deux_mains)
        st = [json.loads(l)["status"] for l in ((OUT2 if args.deux_mains else OUT) / "_faits.jsonl").read_text().splitlines()]
        print({k: st.count(k) for k in sorted(set(st))})
    if args.mesurer:
        from src.app_logic import load_recognizer
        rec = load_recognizer(pathlib.Path(args.modele).expanduser() if args.modele else None)
        print(f"modele : {len(rec.signs)} signes, {rec.n_points} points")
        root = OUT2 if args.deux_mains else OUT
        data = load(None if args.decoupage == "tout" else args.decoupage, root)
        if not data:
            sys.exit("rien d'extrait : lancez d'abord --extraire")
        a1, a3, n, per = measure(rec, data)
        print(f"ASL Citizen ({args.decoupage}) : bon signe {a1:.1f} %, dans le top 3 {a3:.1f} % (n = {n} videos)")
        kag = set(kaggle_signs)
        for name, keep in (("signes Kaggle + webcam", lambda k: k in kag), ("signes webcam seulement", lambda k: k not in kag)):
            sub = {k: v for k, v in per.items() if keep(k)}
            if sub:
                ok = sum(a for a, _ in sub.values()); tot = sum(b for _, b in sub.values())
                print(f"  {name} : {len(sub)} signes, bon signe {100 * ok / tot:.1f} % (n = {tot})")
        worst = sorted(per.items(), key=lambda kv: kv[1][0] / kv[1][1])[:10]
        n_ref = {k: len(v) for k, v in load("train", root).items()}
        for k, v in load("val", root).items():
            n_ref[k] = n_ref.get(k, 0) + len(v)
        print("  selon le nombre de videos webcam d'entrainement du signe (train + val) :")
        for lo, hi in ((0, 15), (15, 20), (20, 30), (30, 999)):
            sub = [per[k] for k in per if lo <= n_ref.get(k, 0) < hi]
            if sub:
                print(f"    {lo:>3}-{hi if hi < 999 else '+':<3} : {len(sub):3d} signes, bon signe "
                      f"{100 * sum(a for a, _ in sub) / sum(b for _, b in sub):.1f} %")
        conf = sorted(measure.confusions.items(), key=lambda kv: -kv[1])[:15]
        print("confusions les plus frequentes (vrai -> propose) : "
              + ", ".join(f"{a}->{b} {c}" for (a, b), c in conf))
        print("signes les moins bien reconnus : " + ", ".join(f"{s} {ok}/{t}" for s, (ok, t) in worst))
        c = np.array(measure.conf)
        if len(c):
            for th in sorted({0.2, round(rec.threshold, 2)}):
                low = c[:, 0] < th
                print(f"confiance sous {th:.2f}{' (seuil actuel)' if abs(th - rec.threshold) < 1e-6 else ''} : "
                      f"{100 * low.mean():.1f} % des videos (l'application demande le signe) ; bon signe quand sur "
                      f"{100 * c[~low, 1].mean():.1f} %, quand elle hesite {100 * c[low, 1].mean() if low.any() else 0:.1f} %")
        if args.voisins:
            from src.neighbors import NeighborVote
            tr = load("train", root)
            for k, v in load("val", root).items():
                tr.setdefault(k, []).extend(v)
            nv = NeighborVote(rec, tr)
            for w in (args.voisins,):
                b1, b3, _, bper = measure(rec, data, predict=lambda g: nv.predict(g, w))
                parts = []
                for name, keep in (("Kaggle + webcam", lambda k: k in kag), ("webcam seuls", lambda k: k not in kag)):
                    sub = [v for k, v in bper.items() if keep(k)]
                    parts.append(f"{name} {100 * sum(a for a, _ in sub) / max(1, sum(b for _, b in sub)):.1f} %")
                print(f"+ vote des voisins (poids {w}) : bon signe {b1:.1f} %, top 3 {b3:.1f} % ; " + ", ".join(parts))
                hard = ["gone", "university", "videophone", "zoomoff", "pretend", "sink"]
                print("  signes difficiles : " + ", ".join(f"{k} {bper[k][0]}/{bper[k][1]} (avant {per[k][0]})" for k in hard if k in bper))
        if rec.n_points >= 26:
            # le modele s'appuie-t-il sur le GESTE de l'autre main, ou seulement sur sa presence ?
            # meme mesure avec l'autre main cachee (position de repos, comme une video Kaggle)
            from src.preprocessing import OTHER_REST
            hid = {k: [np.concatenate([g[:, :24], np.tile(np.array([[*OTHER_REST, 0]] * 2, np.float32), (len(g), 1, 1))], 1)
                       for g in v] for k, v in data.items()}
            h1, h3, _, hper = measure(rec, hid)
            hk = [v for k, v in hper.items() if k in kag]
            print(f"autre main cachee : bon signe {h1:.1f} %, top 3 {h3:.1f} % ; signes Kaggle + webcam "
                  f"{100 * sum(a for a, _ in hk) / max(1, sum(b for _, b in hk)):.1f} %")
