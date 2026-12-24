"""Mesure du juge de l'autre main (src/other_hand.py) AVANT de l'afficher dans l'application.

Pour chaque signe a deux mains de data/asl_citizen_2mains (autre main vue plus de la moitie du
temps chez les natifs) : references = signeurs train + val, tests = signeurs test (jamais vus).
  - BONS GESTES : part signalee a tort (faute / incertain) ;
  - VRAIES FAUTES AJOUTEES aux memes gestes : part detectee (faute ou incertain) :
      autre main absente (jamais vue), deplacee de 0,25 et 0,5 largeur d'epaules,
      immobile (figee a sa position moyenne).

Compare v1 (un seul ecart global) et v2 (presence, position, mouvement jugés separement).

Usage (quelques minutes, rien a extraire) :
  python scripts/evaluate_other_hand.py
"""
import pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from src.preprocessing import OTHER_REST
from src.other_hand import OtherHandJudge, OtherHandJudge2, seen_mask, family_values, MOVE_MIN


def absent(s):
    s = s.copy(); s[:, 24:26, :2] = OTHER_REST; return s


def shifted(d):
    def f(s, rng):
        s = s.copy(); m = seen_mask(s)
        a = rng.uniform(0, 2 * np.pi)
        s[m, 24:26, :2] += d * np.array([np.cos(a), np.sin(a)], np.float32)
        return s
    return f


def frozen(s):
    s = s.copy(); m = seen_mask(s)
    if m.any():
        s[m, 24:26, :2] = s[m, 24:26, :2].mean(0)
    return s


FAULTS = {"absente": lambda s, r: absent(s), "deplacee_0.25": shifted(0.25),
          "deplacee_0.5": shifted(0.5), "immobile": lambda s, r: frozen(s)}


def evaluate(by_split, log=print, judge=OtherHandJudge):
    """by_split : {signe: {'ref': [...], 'test': [...]}} -> (verdicts bons gestes, detection par faute, signes).
    « immobile » n'est compte que pour les signes ou les natifs bougent l'autre main (sinon une
    autre main figee est justement le bon geste)."""
    rng = np.random.default_rng(0)
    good, det, used = [], {k: [] for k in FAULTS}, []
    for s, d in sorted(by_split.items()):
        if len(d["ref"]) < 10 or not d["test"]:
            continue
        j = judge().fit(d["ref"])
        if not j.active:
            continue
        used.append(s)
        moves = np.median([family_values(r)[2] for r in d["ref"]]) > MOVE_MIN
        for g in d["test"]:
            good.append(j.judge(g)["statut"])
            for k, fn in FAULTS.items():
                if k == "immobile" and not moves:
                    continue
                det[k].append(j.judge(fn(g, rng))["statut"] != "conforme")
    return good, det, used


if __name__ == "__main__":
    from asl_citizen import OUT2
    data = {}
    for d in sorted(p for p in OUT2.iterdir() if p.is_dir()) if OUT2.exists() else []:
        for f in sorted(d.glob("*.npy")):
            s = np.load(f)
            if s.shape[1] >= 26 and len(s) >= 6:
                data.setdefault(d.name, {"ref": [], "test": []})["test" if f.name.startswith("test__") else "ref"].append(s)
    if not data:
        sys.exit("rien dans data/asl_citizen_2mains : lancez d'abord asl_citizen.py --extraire --deux-mains --tous")
    for name, judge in (("v1 (ecart global)", OtherHandJudge), ("v2 (3 familles)", OtherHandJudge2)):
        good, det, used = evaluate(data, judge=judge)
        n = len(good)
        print(f"\n=== {name} : {len(used)} signes a deux mains (sur {len(data)})")
        print(f"BONS GESTES (signeurs jamais vus, n = {n}) : faute {100 * good.count('faute') / n:.1f} %, "
              f"incertain {100 * good.count('incertain') / n:.1f} %, conforme {100 * good.count('conforme') / n:.1f} %")
        print("VRAIES FAUTES AJOUTEES : part signalee (faute ou incertain)")
        print("  " + "   ".join(f"{k} {100 * np.mean(v):.0f} % (n = {len(v)})" for k, v in det.items()))
