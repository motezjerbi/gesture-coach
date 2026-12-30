"""Cree la page de demonstration a montrer ou a envoyer (un seul fichier HTML).

    python scripts/creer_demo.py                              # les deux videos d'exemple de assets/demo/
    python scripts/creer_demo.py ma_video.mp4 "Mon titre"     # votre video
"""
import pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import actions as A, demo

OUT = ROOT / "outputs/demo/gesture-coach-demo.html"
SAMPLES = [("test_lecture.mp4", "Salle d'attente"), ("test_telephone.mp4", "Arrêt de bus")]


def main(args):
    if args:
        todo = [(pathlib.Path(args[0]), args[1] if len(args) > 1 else pathlib.Path(args[0]).stem, "")]
    else:
        todo = [(ROOT / "assets/demo" / f, title, demo.MEVA) for f, title in SAMPLES]
    for path, *_ in todo:
        if not path.exists():
            sys.exit(f"Vidéo introuvable : {path}")
    print("Chargement du modèle…", flush=True)
    model = A.ActionModel()
    print("Modèle réentraîné." if model.tuned else "Modèle de base : le modèle réentraîné est absent du dossier models/.")
    scenes = []
    for path, title, credit in todo:
        print(f"Analyse de {path.name} (environ une minute)…", flush=True)
        scenes.append(demo.scene(path, A.analyse(path, model), title, credit))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(demo.page(scenes, model.tuned), encoding="utf-8")
    print(f"Page prête ({OUT.stat().st_size / 1e6:.0f} Mo) : {OUT}")


if __name__ == "__main__":
    main(sys.argv[1:])
