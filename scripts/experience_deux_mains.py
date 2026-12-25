"""Experience : la reconnaissance gagne-t-elle a voir l'AUTRE main ?

Aujourd'hui seule la main principale est suivie. Beaucoup de signes se font a deux mains
(alarm : l'index tape la paume de l'autre main ; brown : une seule main), et c'est peut-etre
ce qui manque pour departager certaines confusions. Les fichiers Kaggle contiennent deja les
deux mains : on peut donc mesurer le gain SANS refaire l'extraction des videos ASL Citizen.

Le script lit les fichiers bruts Kaggle des signes de data/processed, ajoute 2 points (poignet
et bout de l'index de l'autre main, par rapport aux epaules ; main absente = au repos), puis
entraine deux modeles identiques (meme decoupage, memes reglages), sans puis avec l'autre main,
et les compare sur des PERSONNES jamais vues a l'entrainement.

Resultat chez Lolo : les fichiers Kaggle ne montrent presque jamais l'autre main (videos
filmees au telephone tenu dans l'autre main), donc rien a mesurer. D'ou --citizen : les
signeurs ASL Citizen sont devant une webcam, les deux mains libres. Il faut d'abord extraire
quelques signes avec les deux mains (asl_citizen.py --extraire --deux-mains).

Usage :
  python scripts/experience_deux_mains.py                  # ~45 min a 1 h sur CPU (80 signes)
  python scripts/experience_deux_mains.py --citizen        # sur data/asl_citizen_2mains, decoupage officiel
  python scripts/experience_deux_mains.py --max-par-signe 60 --epoques 20   # essai rapide
Rien n'est ecrit dans models/ ni data/ : c'est une mesure.
"""
import argparse, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd
from src.preprocessing import load_hand_and_location, with_location
from src.recognizer import Recognizer, SYNONYMS


def build(rows, min_frames=5):
    """rows : lignes de train.csv (avec colonne file). Retourne {signe: [(personne, seq24, seq26, part_autre)]}."""
    out = {}
    for _, r in rows.iterrows():
        hand, loc, fc, oth, _ = load_hand_and_location(r.file, face=True, other=True)
        if len(hand) < min_frames or np.isnan(loc).all():
            continue
        seen = float(np.mean(np.abs(oth[:, :2] - (0.0, 1.5)).sum(1) > 1e-6))   # part des images ou l'autre main est vue
        s24 = with_location(hand, np.concatenate([loc, fc], 1))
        s26 = with_location(hand, np.concatenate([loc, fc, oth], 1))
        out.setdefault(r.sign, []).append((r.participant_id, s24, s26, seen))
    return out


def compare(data, n_test_people=4, epochs=40, seed=0, log=print, test_p=None):
    """Decoupage par personne, puis meme entrainement sans (24 points) et avec (26 points) l'autre main.
    Retourne {nom: {signe: (bons, total)}}, {nom: top3 global}, personnes de test."""
    people = sorted({p for v in data.values() for p, *_ in v})
    rng = np.random.default_rng(seed)
    if test_p is None:
        test_p = set(rng.choice(people, min(n_test_people, max(1, len(people) // 4)), replace=False).tolist())
    res, top3 = {}, {}
    for name, k in (("une main", 1), ("deux mains", 2)):
        train = {s: [x[k] for x in v if x[0] not in test_p] for s, v in data.items()}
        train = {s: v for s, v in train.items() if v}
        t = time.time()
        rec = Recognizer.train(train, epochs=epochs, seed=seed, log=None, width=2.0)
        per, t3 = {}, []
        for s, v in data.items():
            target = SYNONYMS.get(s, s) if SYNONYMS.get(s, s) in rec.signs else s
            for x in v:
                if x[0] in test_p and len(x[k]) >= 6:
                    names = [n for n, _ in rec.predict(x[k])[0]]
                    ok, tot = per.get(s, (0, 0))
                    per[s] = (ok + (names[0] == target), tot + 1)
                    t3.append(target in names)
        res[name], top3[name] = per, 100 * np.mean(t3)
        if log:
            log(f"{name:10s} : entraine en {time.time() - t:.0f} s")
    return res, top3, test_p


def acc(per, keys=None):
    keys = per if keys is None else [k for k in keys if k in per]
    ok = sum(per[k][0] for k in keys); tot = sum(per[k][1] for k in keys)
    return 100 * ok / max(1, tot), tot


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(ROOT / "data/raw"))
    ap.add_argument("--max-par-signe", type=int, default=150)
    ap.add_argument("--epoques", type=int, default=0, help="defaut : 80 au-dela de 30 signes, sinon 40")
    ap.add_argument("--personnes-test", type=int, default=4)
    ap.add_argument("--citizen", action="store_true", help="videos ASL Citizen extraites avec les deux mains")
    args = ap.parse_args()

    if args.citizen:
        from asl_citizen import OUT2
        from src.preprocessing import OTHER_REST
        data = {}
        for d in sorted(p for p in OUT2.iterdir() if p.is_dir()) if OUT2.exists() else []:
            for f in sorted(d.glob("*.npy")):
                s26 = np.load(f)
                seen = float(np.mean(np.abs(s26[:, 24, :2] - OTHER_REST).sum(1) > 1e-6))
                data.setdefault(d.name, []).append(("test" if f.name.startswith("test__") else "train",
                                                    s26[:, :24], s26, seen))
        if not data:
            sys.exit("rien dans data/asl_citizen_2mains : lancez d'abord asl_citizen.py --extraire --deux-mains")
        two_handed = [s for s in data if np.median([x[3] for x in data[s]]) > 0.5]
        print(f"{len(data)} signes, {sum(map(len, data.values()))} videos ; autre main visible plus de la moitie du temps "
              f"pour {len(two_handed)} signes :")
        print("  " + ", ".join(f"{s} {100 * np.median([x[3] for x in v]):.0f} %"
                               for s, v in sorted(data.items(), key=lambda kv: -np.median([x[3] for x in kv[1]]))))
        # peu de videos : on repete avec 3 tirages et on additionne, pour ne pas conclure sur du bruit
        res, top3 = {}, {}
        for g in range(3):
            r, t3, _ = compare(data, epochs=args.epoques or 40, seed=g, test_p={"test"})
            for name in r:
                for k, (ok, tot) in r[name].items():
                    a, b = res.setdefault(name, {}).get(k, (0, 0))
                    res[name][k] = (a + ok, b + tot)
                top3[name] = top3.get(name, 0) + t3[name] / 3
        print("\nsigneurs de test ASL Citizen (jamais vus), 3 entrainements additionnes")
        for name in res:
            a, n = acc(res[name]); a2, n2 = acc(res[name], two_handed); a1, n1 = acc(res[name], set(data) - set(two_handed))
            print(f"{name:10s} : bon signe {a:.1f} % (top 3 {top3[name]:.1f} %, n = {n}) | "
                  f"signes a deux mains {a2:.1f} % (n = {n2}) | a une main {a1:.1f} % (n = {n1})")
        d = {s: acc(res["deux mains"], [s])[0] - acc(res["une main"], [s])[0] for s in res["une main"]}
        ch = sorted(d.items(), key=lambda kv: kv[1])
        print("plus gros gains (points) : " + (", ".join(f"{s} {v:+.0f}" for s, v in ch[::-1][:10] if v > 0) or "aucun"))
        print("plus grosses pertes      : " + (", ".join(f"{s} {v:+.0f}" for s, v in ch[:10] if v < 0) or "aucune"))
        sys.exit()

    raw = pathlib.Path(args.raw).expanduser()
    df = pd.read_csv(raw / "train.csv")
    files = {p.name: p for p in raw.rglob("*.parquet")}
    df["file"] = [files.get(pathlib.Path(p).name) for p in df.path]
    signs = sorted(p.stem for p in (ROOT / "data/processed").glob("*.npz")
                   if not p.stem.endswith(("_loc", "_face", "_other")))
    rows = df[df.file.notna() & df.sign.isin(signs)].groupby("sign").head(args.max_par_signe)
    t = time.time()
    print(f"lecture de {len(rows)} fichiers Kaggle ({rows.sign.nunique()} signes)...")
    data = build(rows)
    print(f"lu en {time.time() - t:.0f} s")
    two = sorted(data, key=lambda s: -np.median([x[3] for x in data[s]]))
    two_handed = [s for s in data if np.median([x[3] for x in data[s]]) > 0.5]
    print(f"signes ou l'autre main est visible plus de la moitie du temps : {len(two_handed)}/{len(data)}")
    print("  " + ", ".join(f"{s} {100 * np.median([x[3] for x in data[s]]):.0f} %" for s in two[:20]))

    epochs = args.epoques or (80 if len(data) > 30 else 40)
    res, top3, test_p = compare(data, args.personnes_test, epochs)
    print(f"\npersonnes de test (jamais vues) : {', '.join(map(str, sorted(test_p)))}")
    for name in res:
        a, n = acc(res[name]); a2, n2 = acc(res[name], two_handed); a1, n1 = acc(res[name], set(data) - set(two_handed))
        print(f"{name:10s} : bon signe {a:.1f} % (top 3 {top3[name]:.1f} %, n = {n}) | "
              f"signes a deux mains {a2:.1f} % (n = {n2}) | a une main {a1:.1f} % (n = {n1})")
    d = {s: acc(res["deux mains"], [s])[0] - acc(res["une main"], [s])[0] for s in res["une main"]}
    ch = sorted(d.items(), key=lambda kv: kv[1])
    print("plus gros gains (points) : " + (", ".join(f"{s} {v:+.0f}" for s, v in ch[::-1][:10] if v > 0) or "aucun"))
    print("plus grosses pertes      : " + (", ".join(f"{s} {v:+.0f}" for s, v in ch[:10] if v < 0) or "aucune"))
