"""Adapte la reconnaissance a VOS videos (celles confirmees dans l'interface, data/perso/).

Usage :
  python scripts/adapt_recognizer.py            # ~2-5 min sur CPU
Le modele de base (models/reconnaissance.pt) n'est pas modifie : le modele adapte est
sauve dans models/reconnaissance_perso.pt et l'interface l'utilise automatiquement.
Pour revenir au modele de base : supprimer models/reconnaissance_perso.pt.
Si l'on reentraine le modele de base, relancer ce script (sinon le modele de base, plus
recent, est utilise).
"""
import pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import app_logic as al

perso = al.list_perso()
if not perso:
    sys.exit("Aucune video confirmee dans data/perso/ : confirmez d'abord des videos dans l'interface.")
print("videos confirmees : " + ", ".join(f"{k} ({len(v)})" for k, v in perso.items()))
n = al.adapt_recognizer()
print(f"modele adapte a {n} videos -> {al.PERSO_MODEL}")
