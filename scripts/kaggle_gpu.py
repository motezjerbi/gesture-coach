"""Lance les calculs sur une carte graphique gratuite de Kaggle, depuis votre terminal.

    python scripts/kaggle_gpu.py envoyer professeur      # demarre (PC eteint possible)
    python scripts/kaggle_gpu.py etat professeur         # ou en est-il ?
    python scripts/kaggle_gpu.py annuler professeur      # retire l'envoi tant qu'il attend dans la file de Kaggle
    python scripts/kaggle_gpu.py recuperer professeur    # a la fin : affiche les resultats

professeur : entraine un gros modele et le compare a l'application, sans rien changer au PC (ses fichiers, tres
lourds, restent sur Kaggle : seuls les resultats sont telecharges). Plus anciens : recette, qui choisit comment combiner les modeles deja entraines (carnets actions-2, gros-plan et actions-3, relus sur
Kaggle : ne pas les supprimer). Plus anciens : modele3 (entrainement avec bien plus de videos de pres), gros-plan
(deuxieme modele, visage et mains) et mesure (les deux premiers reunis).
Il faut la cle ~/.kaggle/kaggle.json et un compte Kaggle au numero de telephone verifie.
Le carnet cree est prive. Il utilise le quota gratuit de carte graphique (30 h par semaine).
"""
import json, pathlib, subprocess, sys, tempfile
ROOT = pathlib.Path(__file__).resolve().parents[1]
FIRST = "gesture-coach-actions-2"      # carnet du modele actuel
CLOSE = "gesture-coach-gros-plan"      # un carnet par travail : les precedents restent intacts
THIRD = "gesture-coach-actions-3"
REPO = "https://github.com/motezjerbi/gesture-coach.git"
BRANCH = "claude/project-thread-yedx3c"
RUN = f'''import subprocess
def run(*c, check=True):
    print("$", *c, flush=True)
    subprocess.run(c, check=check)
run("ffmpeg", "-version")
run("git", "clone", "--depth", "1", "-b", "{BRANCH}", "{REPO}", "/tmp/gesture-coach")
'''
TRAIN = '''run("python", "-u", "/tmp/gesture-coach/scripts/train_gpu.py", "--exiger-gpu", "--travail", "/tmp/gpu",
    "--sortie", "/kaggle/working", %s)
'''
MEASURE = '''run("python", "-u", "/tmp/gesture-coach/scripts/mesurer_videos.py", "--entree", "/kaggle/input",
    "--sortie", "/kaggle/working"%s)
'''
# {travail: (carnet, carnets relus, programme, dossier des resultats, fichiers a afficher)}
JOBS = {
    # sans « check=False » : si l'entrainement echoue, la comparaison n'a pas de sens
    "professeur": ("gesture-coach-professeur", [CLOSE, THIRD],
                   RUN + 'run("pip", "install", "-q", "transformers>=4.53")\n'
                   + TRAIN % '"--plus", "--professeur", "--passages", "8", "--par-passage", "8000", "--heures", "5"'
                   + MEASURE.replace("mesurer_videos", "choisir_recette") % ', "--professeur", "/kaggle/working/predictions.npz"',
                   ROOT / "outputs/professeur", ("resultats.txt", "professeur.txt")),
    "recette": ("gesture-coach-recette", [FIRST, CLOSE, THIRD],
                RUN + MEASURE.replace("mesurer_videos", "choisir_recette") % "", ROOT / "outputs/recette", ("recette.txt",)),
    # la mesure peut echouer sans perdre l'entrainement
    "modele3": (THIRD, [FIRST], RUN + TRAIN % '"--plus", "--passages", "14", "--par-passage", "8000"'
                + MEASURE % ', "--nouveau", "/kaggle/working/mvit_actions.pt", check=False',
                ROOT / "models/gpu3", ("resultats.txt", "mesure.txt")),
    "gros-plan": (CLOSE, [FIRST], RUN + TRAIN % '"--gros-plan", "--premier", "/kaggle/input"',
                  ROOT / "models/gros_plan", ("resultats.txt",)),
    "mesure": ("gesture-coach-mesure", [FIRST, CLOSE], RUN + MEASURE % "", ROOT / "outputs/mesure", ("mesure.txt",))}


def username():
    f = pathlib.Path.home() / ".kaggle/kaggle.json"
    if not f.exists():
        sys.exit(f"Cle Kaggle absente ({f}). Sur kaggle.com > Settings > API, creez-la puis copiez-la ici.")
    return json.loads(f.read_text())["username"]


def metadata(user, job):
    slug, sources = JOBS[job][:2]
    return {"id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
            "kernel_sources": [f"{user}/{s}" for s in sources], "model_sources": []}


def kaggle(*args):
    return subprocess.run([sys.executable, "-m", "kaggle", *args]).returncode


def main(cmd="", job=""):
    if job not in JOBS:
        print(__doc__)
        return 1
    user = username()
    slug, _, run, out, reports = JOBS[job]
    ref = f"{user}/{slug}"
    if cmd == "envoyer":
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            (d / "run.py").write_text(run)
            (d / "kernel-metadata.json").write_text(json.dumps(metadata(user, job), indent=1))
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
        out.mkdir(parents=True, exist_ok=True)
        for r in reports:
            (out / r).unlink(missing_ok=True)          # sinon un ancien resultat serait affiche si l'envoi echoue
        only = ()
        if job == "professeur":                            # le reste pese plusieurs Go
            r = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "output", "--help"], capture_output=True, text=True)
            if "--file-pattern" not in r.stdout:
                print("Outil Kaggle trop ancien. Lancez : pip install -U kaggle   puis recommencez.")
                return 1
            only = "--file-pattern", r".*(\.txt|predictions\.npz)$"
        code = kaggle("kernels", "output", ref, "-p", str(out), "-o", *only)
        texts = [(out / r).read_text() for r in reports if (out / r).exists()]
        print("\n" + "\n".join(texts) if texts else "\nPas encore de resultats : verifiez avec « etat ».")
        return code
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
