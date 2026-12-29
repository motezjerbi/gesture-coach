"""Lance l'entrainement complet sur une carte graphique gratuite de Kaggle, depuis votre terminal.

    python scripts/kaggle_gpu.py envoyer      # demarre le deuxieme modele (plusieurs heures, PC eteint possible)
    python scripts/kaggle_gpu.py etat         # ou en est-il ?
    python scripts/kaggle_gpu.py annuler      # retire l'envoi tant qu'il attend dans la file de Kaggle
    python scripts/kaggle_gpu.py recuperer    # a la fin : resultats et modele dans models/gros_plan/

Le deuxieme modele ne voit que le visage et les mains. Le premier (carnet gesture-coach-actions-2) est relu sur
Kaggle pour mesurer les deux ensemble.
Il faut la cle ~/.kaggle/kaggle.json et un compte Kaggle au numero de telephone verifie.
Le carnet cree est prive. Il utilise le quota gratuit de carte graphique (30 h par semaine).
"""
import json, pathlib, subprocess, sys, tempfile
ROOT = pathlib.Path(__file__).resolve().parents[1]
SLUG = "gesture-coach-gros-plan"       # un carnet par entrainement : les precedents restent intacts
FIRST = "gesture-coach-actions-2"      # carnet du premier modele
REPO = "https://github.com/motezjerbi/gesture-coach.git"
BRANCH = "claude/project-thread-yedx3c"
OUT = ROOT / "models/gros_plan"

RUN = f'''import subprocess
def run(*c):
    print("$", *c, flush=True)
    subprocess.run(c, check=True)
run("ffmpeg", "-version")
run("git", "clone", "--depth", "1", "-b", "{BRANCH}", "{REPO}", "/tmp/gesture-coach")
run("python", "-u", "/tmp/gesture-coach/scripts/train_gpu.py", "--exiger-gpu", "--travail", "/tmp/gpu", "--sortie", "/kaggle/working",
    "--gros-plan", "--premier", "/kaggle/input")
'''


def username():
    f = pathlib.Path.home() / ".kaggle/kaggle.json"
    if not f.exists():
        sys.exit(f"Cle Kaggle absente ({f}). Sur kaggle.com > Settings > API, creez-la puis copiez-la ici.")
    return json.loads(f.read_text())["username"]


def metadata(user):
    return {"id": f"{user}/{SLUG}", "title": SLUG, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
            "kernel_sources": [f"{user}/{FIRST}"], "model_sources": []}


def kaggle(*args):
    return subprocess.run([sys.executable, "-m", "kaggle", *args]).returncode


def main(cmd):
    user = username()
    ref = f"{user}/{SLUG}"
    if cmd == "envoyer":
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            (d / "run.py").write_text(RUN)
            (d / "kernel-metadata.json").write_text(json.dumps(metadata(user), indent=1))
            code = kaggle("kernels", "push", "-p", str(d))
        print(f"\nSuivi : https://www.kaggle.com/code/{ref}")
        return code
    if cmd == "etat":
        return kaggle("kernels", "status", ref)
    if cmd == "annuler":
        # l'API ne sait pas arreter une attente : on supprime le carnet, vide tant qu'il n'a pas demarre
        r = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "status", ref], capture_output=True, text=True)
        print((r.stdout + r.stderr).strip())
        if "QUEUED" not in r.stdout.upper():
            print("\nRien n'est supprime : l'entrainement n'attend pas dans la file.")
            return 1
        return kaggle("kernels", "delete", ref, "--yes")
    if cmd == "recuperer":
        OUT.mkdir(parents=True, exist_ok=True)
        code = kaggle("kernels", "output", ref, "-p", str(OUT), "-o")
        r = OUT / "resultats.txt"
        print("\n" + r.read_text() if r.exists() else "\nPas encore de resultats : verifiez avec « etat ».")
        return code
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) == 2 else ""))
