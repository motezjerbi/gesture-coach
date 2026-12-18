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


def find_member(z, video, index={}):
    if not index:
        for n in z.namelist():
            index[pathlib.Path(n).name] = n
    return index.get(pathlib.Path(video).name)


def extract(zip_path, signs, log=print, limit=None):
    """Points de chaque video de nos signes -> data/asl_citizen/<signe>/<split>__<video>.npy
    (sequence de reconnaissance, 24 points). Reprend la ou on s'etait arrete."""
    from src.video import video_to_dataframe
    from src import app_logic as al
    with zipfile.ZipFile(pathlib.Path(zip_path).expanduser()) as z:
        rows = match(read_splits(z), signs)
        if limit:
            rows = rows[:limit]
        done_file = OUT / "_faits.jsonl"; OUT.mkdir(parents=True, exist_ok=True)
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
                    df, n, with_hand = video_to_dataframe(mp4)
                    pq = mp4.with_suffix(".parquet"); df.to_parquet(pq)
                    kept, info = al.keep_main_segment(pq, 10) if with_hand else (None, None)
                    if kept is None:
                        status = "main absente ou coupee"
                    else:
                        seq, has_loc = al.seq_from_parquet(kept, use_loc="visage")
                        if not has_loc or len(seq) < 6:
                            status = "epaules absentes"
                        else:
                            d = OUT / r["sign"]; d.mkdir(exist_ok=True)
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


def measure(rec, data, log=print):
    """Precision de la reconnaissance sur {signe: [sequences]} -> (top1, top3, n, par signe)."""
    from src.recognizer import SYNONYMS
    per, t1, t3, n = {}, 0, 0, 0
    for s, seqs in data.items():
        target = SYNONYMS.get(s, s) if SYNONYMS.get(s, s) in rec.signs else s
        if target not in rec.signs:
            continue
        ok = 0
        for g in seqs:
            pred, _ = rec.predict(g)
            names = [p for p, _ in pred]
            n += 1; ok += names[0] == target; t1 += names[0] == target; t3 += target in names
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
    ap.add_argument("--mesurer", action="store_true")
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
    if args.chercher:
        with zipfile.ZipFile(pathlib.Path(args.zip).expanduser()) as z:
            glosses = sorted({r["gloss"] for r in read_splits(z)})
        for w in args.chercher.split(","):
            hits = [g for g in glosses if w.strip().lower() in norm_gloss(g)]
            print(f"{w.strip():12s} -> {', '.join(hits[:15]) or '(rien)'}")
    if args.extraire:
        extract(args.zip, signs, limit=args.limite)
        st = [json.loads(l)["status"] for l in (OUT / "_faits.jsonl").read_text().splitlines()]
        print({k: st.count(k) for k in sorted(set(st))})
    if args.mesurer:
        from src.app_logic import load_recognizer
        rec = load_recognizer()
        data = load(None if args.decoupage == "tout" else args.decoupage)
        if not data:
            sys.exit("rien d'extrait : lancez d'abord --extraire")
        a1, a3, n, per = measure(rec, data)
        print(f"ASL Citizen ({args.decoupage}) : bon signe {a1:.1f} %, dans le top 3 {a3:.1f} % (n = {n} videos)")
        worst = sorted(per.items(), key=lambda kv: kv[1][0] / kv[1][1])[:10]
        print("signes les moins bien reconnus : " + ", ".join(f"{s} {ok}/{t}" for s, (ok, t) in worst))
