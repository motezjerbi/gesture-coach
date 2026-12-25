"""Entraine la reconnaissance automatique du signe sur tous les signes de data/processed.

Usage :
  python scripts/train_recognizer.py            # entraine sur tout, sauve models/reconnaissance.pt (~2 min pour 21 signes, ~30 min pour 80 signes)
  python scripts/train_recognizer.py --max-par-signe 150   # plus rapide si beaucoup de signes
  python scripts/train_recognizer.py --eval     # mesure d'abord la precision (natifs mis de cote,
                                                # format video perso, signes inconnus) puis entraine
"""
import argparse, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from src.recognizer import Recognizer, SYNONYMS
from src.reliability import long_version
from src.app_logic import list_signs, load_sign, load_sign_for_recognition

ap = argparse.ArgumentParser()
ap.add_argument("--eval", action="store_true")
ap.add_argument("--epochs", type=int, default=None, help="defaut : 40 jusqu'a 30 signes, 80 au-dela")
ap.add_argument("--seuil", type=float, default=None, help="confiance minimale ; defaut : 0,4 jusqu'a 30 signes, 0,3 au-dela")
ap.add_argument("--largeur", type=float, default=2.0, help="taille du reseau (1 = petit, 2 = defaut)")
ap.add_argument("--max-par-signe", type=int, default=None,
                help="garder au plus N gestes par signe (entrainement plus court sur beaucoup de signes)")
ap.add_argument("--sans-mouvement", action="store_true", help="sans direction / vitesse du poignet (comparaison)")
ap.add_argument("--citizen", action="store_true", help="ajoute les videos ASL Citizen extraites (signeurs train et val)")
ap.add_argument("--citizen-poids", type=int, default=3, help="chaque video ASL Citizen compte N fois (elles sont peu nombreuses mais proches des videos perso)")
ap.add_argument("--equilibre", type=float, default=0.0,
                help="0 = chaque geste compte pareil, 1 = chaque signe compte pareil (0.5 = entre les deux)")
ap.add_argument("--reseaux", type=int, default=1,
                help="nombre de reseaux entraines dont on moyenne les avis (3 = plus fiable, 3 fois plus long)")
ap.add_argument("--robuste", action="store_true",
                help="plus robuste aux differences entre signeurs (decalages propres a un signeur, melange de videos du meme signe)")
ap.add_argument("--deux-mains", action="store_true",
                help="ajoute l'autre main (26 points) : demande build_signs.py --refaire et asl_citizen.py --extraire --deux-mains --tous")
ap.add_argument("--inconnus", type=int, default=4, help="signes retires pour tester le refus d'un signe inconnu")
args = ap.parse_args()

signs = [s for s in list_signs() if (ROOT / f"data/processed/{s}_loc.npz").exists()]
no_face = [s for s in signs if not (ROOT / f"data/processed/{s}_face.npz").exists()]
face = not no_face
if args.deux_mains:
    from src.app_logic import has_two_hands
    miss = [s for s in signs if not has_two_hands(s)]
    if miss or not face:
        sys.exit(f"--deux-mains : {len(miss)} signes sans fichier _other.npz : relancez build_signs.py --refaire")
data = {s: list((load_sign_for_recognition(s, two_hands=args.deux_mains) if face else load_sign(s)).values()) for s in signs}
if not face:
    print(f"ATTENTION : pas de position par rapport au visage ({len(no_face)} signes sans fichier _face.npz).\n"
          "  Pour l'ajouter, relancez d'abord scripts/build_signs.py (voir docs/RECOGNITION.md).")
if args.citizen:
    sys.path.insert(0, str(ROOT / "scripts"))
    from asl_citizen import load as load_citizen, OUT, OUT2
    extra = {}
    for sp in ("train", "val"):
        for k, v in load_citizen(sp, OUT2 if args.deux_mains else OUT).items():
            extra.setdefault(k, []).extend(v)
    if not face:
        sys.exit("--citizen demande les fichiers *_face.npz (build_signs.py --refaire)")
    n_new, npt = 0, 26 if args.deux_mains else 24
    for k, v in extra.items():
        if k in data:
            data[k] += [x[:, :npt] for x in v] * args.citizen_poids
        elif len(v) >= 15:                       # signe present seulement dans ASL Citizen (meme seuil que l'interface)
            data[k] = [x[:, :npt] for x in v] * args.citizen_poids
            n_new += 1
    if n_new:
        print(f"+ {n_new} signes presents seulement dans ASL Citizen")
    print(f"+ {sum(map(len, extra.values()))} videos ASL Citizen (signeurs train/val), comptees {args.citizen_poids} fois")
if args.max_par_signe:
    pick = np.random.default_rng(0)
    data = {s: [v[i] for i in sorted(pick.permutation(len(v))[:args.max_par_signe])] for s, v in data.items()}
print(f"{len(data)} signes ({len(signs)} Kaggle), {sum(map(len, data.values()))} gestes")
# Plus il y a de signes, plus la confiance se repartit et plus il faut d'entrainement.
# Mesures (docs/RECOGNITION.md) : 21 signes -> 40 epoques suffisent, seuil 0,4 ;
# 80 signes -> la perte baissait encore a 40 epoques, et au seuil 0,4 31 % des bons signes
# etaient signales « peu de confiance » (20 % au seuil 0,3).
many = len(signs) > 30
args.epochs = args.epochs or (80 if many else 40)
args.seuil = args.seuil or (0.3 if many else 0.4)
print(f"{args.epochs} epoques, seuil de confiance {args.seuil}")

if args.eval:
    rng = np.random.default_rng(0)
    train, test = {}, {}
    for s, seqs in data.items():
        idx = rng.permutation(len(seqs)); nt = max(3, len(seqs) // 5)
        test[s] = [seqs[i] for i in idx[:nt]]; train[s] = [seqs[i] for i in idx[nt:]]
    syn = set(SYNONYMS) | set(SYNONYMS.values())
    unknown = list(rng.choice([s for s in signs if s not in syn], args.inconnus, replace=False))
    t = time.time()
    rec = Recognizer.train({s: v for s, v in train.items() if s not in unknown}, epochs=args.epochs, width=args.largeur, motion=not args.sans_mouvement, log=None,
                          balance=args.equilibre, members=args.reseaux, robust=args.robuste)
    print(f"entraine en {time.time() - t:.0f} s (sans {', '.join(unknown)})")
    known = [s for s in signs if s not in unknown]

    def acc(make):
        top1 = top3 = n = 0; conf = []
        for s in known:
            for g in test[s]:
                if len(g) < 6:
                    continue
                pred, _ = rec.predict(make(g))
                s_ = SYNONYMS.get(s, s) if SYNONYMS.get(s, s) in rec.signs else s
                n += 1; top1 += pred[0][0] == s_; top3 += s_ in [p for p, _ in pred]
                conf.append(pred[0][1] if pred[0][0] == s_ else None)
        return 100 * top1 / n, 100 * top3 / n, n
    a1 = acc(lambda g: g)
    a2 = acc(lambda g: long_version(g, rng))
    print(f"natifs jamais vus      : bon signe {a1[0]:.1f} %, dans le top 3 {a1[1]:.1f} % (n = {a1[2]})")
    print(f"format video perso     : bon signe {a2[0]:.1f} %, dans le top 3 {a2[1]:.1f} %")
    # seuil de refus : proba max des signes inconnus vs signes connus bien reconnus
    pk = np.array([rec.predict(g)[0][0][1] for s in known for g in test[s] if len(g) >= 6])
    pu = np.array([rec.predict(g)[0][0][1] for s in unknown for g in test[s] + train[s] if len(g) >= 6])
    for th in (0.3, 0.4, 0.5, 0.6, 0.7):
        print(f"seuil {th:.1f} : signe inconnu refuse {100 * np.mean(pu < th):.0f} %, signe connu accepte {100 * np.mean(pk >= th):.0f} %")

t = time.time()
rec = Recognizer.train(data, epochs=args.epochs, width=args.largeur, motion=not args.sans_mouvement,
                       balance=args.equilibre, members=args.reseaux, robust=args.robuste)
rec.threshold = args.seuil
out = ROOT / "models/reconnaissance.pt"; out.parent.mkdir(exist_ok=True)
rec.save(out)
print(f"modele entraine sur {len(rec.signs)} signes en {time.time() - t:.0f} s -> {out}")
