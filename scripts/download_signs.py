"""Telecharge depuis Kaggle seulement les fichiers de quelques signes (au lieu du dataset complet).

Usage :
  python scripts/download_signs.py --top 20 --per-sign 60
  python scripts/download_signs.py --signs hello,thankyou --per-sign 60
  python scripts/download_signs.py --top 20 --zip ~/gesture-translator/asl-100-google-slr.zip
      (si l'archive complete est deja sur le disque : on extrait seulement les fichiers voulus)
Prerequis : la commande `kaggle` fonctionne (cle dans ~/.kaggle/kaggle.json).
Les fichiers deja presents sont sautes : on peut relancer sans risque apres une coupure.
"""
import argparse, pathlib, subprocess, sys, time, zipfile
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="najaf456ali/asl-100-google-slr")
ap.add_argument("--raw", default=str(ROOT / "data/raw"))
ap.add_argument("--signs", default="")
ap.add_argument("--top", type=int, default=0)
ap.add_argument("--per-sign", type=int, default=60)
ap.add_argument("--prefix", default=None, help="dossier devant train_landmark_files dans le dataset Kaggle")
ap.add_argument("--delay", type=float, default=1.5, help="pause entre deux requetes (secondes), pour ne pas etre bloque par Kaggle")
ap.add_argument("--max-fail", type=int, default=5, help="arret apres ce nombre d'echecs consecutifs")
ap.add_argument("--zip", default=None, help="archive Kaggle deja telechargee : extraction locale, sans reseau")
args = ap.parse_args()

raw = pathlib.Path(args.raw).expanduser()
df = pd.read_csv(raw / "train.csv")
have = {p.name for p in raw.rglob("*.parquet")}
signs = [s for s in args.signs.split(",") if s] or list(df.sign.value_counts().index[:args.top])
if not signs:
    sys.exit("Precisez --signs ou --top")
todo = pd.concat([df[df.sign == s].head(args.per_sign) for s in signs])
todo = todo[[pathlib.Path(p).name not in have for p in todo.path]]
print(f"{len(signs)} signes : {', '.join(signs)}")
print(f"{len(todo)} fichiers a telecharger ({len(have)} deja presents)")


if args.zip and len(todo):
    with zipfile.ZipFile(pathlib.Path(args.zip).expanduser()) as z:
        members = {pathlib.Path(n).name: n for n in z.namelist() if n.endswith(".parquet")}
        print(f"archive : {len(members)} fichiers .parquet")
        n_ok = 0
        for p in todo.path:
            m = members.get(pathlib.Path(p).name)
            if m is None:
                continue
            dest = raw / p
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(m))
            n_ok += 1
        print(f"{n_ok}/{len(todo)} fichiers extraits")
    print("Ensuite : python scripts/build_signs.py --signs " + ",".join(signs))
    sys.exit()


def fetch(path):
    remote = (args.prefix or "") + path
    dest = raw / pathlib.Path(path).parent
    dest.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["kaggle", "datasets", "download", args.dataset, "-f", remote, "-p", str(dest), "--quiet"],
                       capture_output=True, text=True)
    z = dest / (pathlib.Path(path).name + ".zip")
    if z.exists():                      # Kaggle zippe parfois les fichiers
        with zipfile.ZipFile(z) as f:
            f.extractall(dest)
        z.unlink()
    ok = (dest / pathlib.Path(path).name).exists()
    return ok, (r.stdout + r.stderr).strip().replace(chr(10), ' | ')[-400:]


if len(todo):
    # 1 requete a la fois, avec une pause, et arret rapide si ca echoue (sinon Kaggle bloque : erreur 429)
    if args.prefix is None:
        ok, msg = fetch(todo.path.iloc[0])
        if not ok:
            sys.exit("Le premier fichier est refuse par Kaggle :\n  " + msg +
                     "\nArret pour ne pas surcharger l'API. Regardez les noms avec :\n  kaggle datasets files "
                     + args.dataset + " --page-size 10\npuis relancez avec --prefix '<dossier>/'")
    paths = list(todo.path)
    fail = consec = 0
    for k, p in enumerate(paths, 1):
        ok, msg = fetch(p)
        fail += not ok
        consec = 0 if ok else consec + 1
        if consec >= args.max_fail:
            sys.exit(f"{consec} echecs de suite, arret. Dernier message : {msg}")
        if k % 25 == 0 or k == len(paths):
            print(f"  {k}/{len(paths)} ({fail} echecs)")
        time.sleep(args.delay)
print("Ensuite : python scripts/build_signs.py --signs " + ",".join(signs))
