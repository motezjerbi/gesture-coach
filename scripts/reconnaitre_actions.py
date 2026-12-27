"""Reconnait les actions du quotidien dans une video, personne par personne.

    python scripts/reconnaitre_actions.py --demo            # telecharge 8 vraies videos et les analyse
    python scripts/reconnaitre_actions.py ma_video.mp4      # vos videos

Ecrit outputs/actions_<nom>.webm (video annotee).
"""
import argparse, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import action_video, actions as A

DEMO = [("telephoner", "talking on cell phone"), ("manger", "eating burger"),
        ("boire", "drinking shots"), ("autre", "jaywalking")]


def demo_videos():
    from scripts.train_actions import fetch
    d = ROOT / "data/actions/essai"
    for action, name in DEMO:
        print("  " + fetch(action, name, "val", 2, set(), d), flush=True)
    return sorted(d.glob("val/*/*.mp4"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="*", type=pathlib.Path)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--sans-video", action="store_true", help="n'ecrit pas la video annotee (plus rapide)")
    ap.add_argument("--strict", action="store_true", help="moins de fausses alertes, plus de « incertain »")
    ap.add_argument("--camera", action="store_true", help="camera fixe, personnes eloignees (plus lent)")
    ap.add_argument("--foule", action="store_true", help="examine tout le monde, meme dans une foule (bien plus lent)")
    a = ap.parse_args()
    vids = list(a.videos) + (demo_videos() if a.demo else [])
    if not vids:
        ap.print_help()
        sys.exit(1)
    model = A.ActionModel()
    print("calcul sur", "carte graphique" if model.device == "cuda" else "processeur",
          "| modele reentraine" if model.tuned else "| modele de base (modele reentraine absent de models/)")
    (ROOT / "outputs").mkdir(exist_ok=True)
    for v in vids:
        t = time.time()
        r = A.analyse(v, model, strict=a.strict, camera=a.camera, everyone=a.foule)
        print(f"\n=== {v.stem} ({r['duree']:.0f} s de video, analysee en {time.time() - t:.0f} s) ===")
        if not r["pistes"]:
            print("  aucune personne assez grande et visible assez longtemps")
        for tid, rows in r["pistes"].items():
            print(f"  P{tid} : " + ", ".join(f"{x:.0f}-{y:.0f} s {A.NAMES.get(l, l)}"
                                            for x, y, l in A.segments([q[:3] for q in rows])))
        if not a.sans_video:
            out = action_video.write(v, r, ROOT / f"outputs/actions_{v.stem}.webm")
            print("  video annotee :", out.relative_to(ROOT))
