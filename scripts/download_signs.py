"""Telecharge depuis Kaggle seulement les fichiers de quelques signes (au lieu du dataset complet).

Usage :
  python scripts/download_signs.py --top 20 --per-sign 60
  python scripts/download_signs.py --signs hello,thankyou --per-sign 60
  python scripts/download_signs.py --top 20 --zip ~/gesture-translator/asl-100-google-slr.zip
      (si l'archive complete est deja sur le disque : on extrait seulement les fichiers voulus)
Prerequis : la commande `kaggle` fonctionne (cle dans ~/.kaggle/kaggle.json).
Les fichiers deja presents sont sautes : on peut relancer sans risque apres une coupure.
"""
import argparse, pathlib, subprocess, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="najaf456ali/asl-100-google-slr")
ap.add_argument("--raw", default=str(ROOT / "data/raw"))
ap.add_argument("--signs", default="")
ap.add_argument("--top", type=int, default=0)
ap.add_argument("--per-sign", type=int, default=60)
ap.add_argument("--prefix", default=None, help="dossier devant train_landmark_files dans le dataset Kaggle")
ap.add_argument("--workers", type=int, default=4)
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


def find_prefix(sample):
    """Cherche dans la liste des fichiers du dataset Kaggle le dossier qui precede le chemin du csv."""
    out = subprocess.run(["kaggle", "datasets", "files", args.dataset, "--csv", "--page-size", "200"],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        name = line.split(",")[0]
        if "train_landmark_files/" in name:
            return name.split("train_landmark_files/")[0]
    return ""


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
    if args.prefix is None:
        ok, msg = fetch(todo.path.iloc[0])
        if not ok:
            args.prefix = find_prefix(todo.path.iloc[0])
            print(f"chemin direct refuse ({msg}) ; essai avec le prefixe '{args.prefix}'")
    paths = list(todo.path)
    done = fail = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for k, (ok, msg) in enumerate(ex.map(fetch, paths), 1):
            done += ok; fail += not ok
            if not ok and fail <= 3:
                print("  echec :", msg)
            if k % 50 == 0 or k == len(paths):
                print(f"  {k}/{len(paths)} ({fail} echecs)")
    if fail == len(paths):
        sys.exit("Aucun fichier telecharge : verifiez `kaggle datasets files " + args.dataset + "` et l'option --prefix")
print("Ensuite : python scripts/build_signs.py --signs " + ",".join(signs))
