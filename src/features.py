"""Description de la main par des angles : (T, 21, 3) -> (T, F).

Pourquoi des angles ? Un angle d'articulation ne change pas quand la camera tourne,
quand la main est plus grande ou plus loin, mais il change beaucoup quand un doigt
se plie. C'est exactement ce que doit voir un coach.

Caracteristiques (22, ou 24 avec l'emplacement) :
  - 15 flexions : 3 articulations x 5 doigts. Angle SIGNE entre deux os consecutifs,
    mesure autour de l'axe lateral du doigt : il ne melange pas la flexion avec
    l'ecartement. Le sens 'plie vers la paume' est fixe par le scoreur a partir des
    donnees (les doigts sont naturellement un peu plies vers la paume) ;
  - 4 ecartements : angle entre deux doigts voisins, dans le plan de la paume ;
  - 3 orientations : la direction de la camera vue depuis la main (composantes de
    l'axe z dans le repere de la main : axe du majeur, axe lateral, normale de la paume).
    Une camera penchee (rotation autour de son propre axe) ne change pas cette direction,
    alors qu'une main tournee (vers la gauche/droite, vers l'avant/arriere) la change ;
  - 2 emplacements (si la sequence a un 22e point) : position du poignet par rapport aux
    epaules. Au fil du temps, ils decrivent aussi le TRAJET de la main (le mouvement).
"""
import numpy as np
from src.degradations import FINGER_CHAINS, signed_bends

FINGERS = list(FINGER_CHAINS)
JOINT_NAMES = ["base", "milieu", "bout"]


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def _angle(u, v):
    return np.arccos(np.clip(np.sum(_unit(u) * _unit(v), -1), -1, 1))


FEATURE_NAMES = ([f"{f} : flexion {j}" for f in FINGERS for j in JOINT_NAMES]
                 + [f"ecart {a}-{b}" for a, b in zip(FINGERS, FINGERS[1:])]
                 + ["inclinaison paume", "inclinaison majeur", "rotation laterale"]
                 + ["emplacement horizontal", "emplacement vertical"])   # si 22 points
# indices des caracteristiques par doigt (pour regrouper les conseils)
FINGER_OF = {i: FINGERS[i // 3] for i in range(15)}


def smooth_time(x, w=3):
    """Moyenne glissante dans le temps : attenue le bruit image par image de MediaPipe."""
    if len(x) < w:
        return x
    pad = np.pad(x, [(w // 2, w // 2)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    return np.mean([pad[k:k + len(x)] for k in range(w)], 0)


def hand_features(seq, smooth=3):
    seq = smooth_time(np.asarray(seq, dtype=np.float64), smooth) if smooth > 1 else np.asarray(seq, np.float64)
    out = [signed_bends(seq, fg)[:, k] for fg in FINGERS for k in range(3)]
    normal = _unit(np.cross(seq[:, 5] - seq[:, 0], seq[:, 17] - seq[:, 0]))
    # ecartement : directions de base des doigts PROJETEES dans le plan de la paume,
    # pour que plier un doigt ne soit pas pris pour un ecartement
    dirs = [seq[:, FINGER_CHAINS[f][1]] - seq[:, FINGER_CHAINS[f][0]] for f in FINGERS]
    dirs = [d - np.sum(d * normal, -1, keepdims=True) * normal for d in dirs]
    for a, b in zip(dirs, dirs[1:]):
        out.append(_angle(a, b))
    out.append(np.arcsin(np.clip(normal[:, 2], -1, 1)))
    axis = _unit(seq[:, 9] - seq[:, 0])
    out.append(np.arcsin(np.clip(axis[:, 2], -1, 1)))
    lateral = _unit(np.cross(normal, axis))
    out.append(np.arcsin(np.clip(lateral[:, 2], -1, 1)))
    if seq.shape[1] == 22:                      # emplacement du poignet (repere des epaules)
        out += [seq[:, 21, 0], seq[:, 21, 1]]
    return np.stack(out, 1).astype(np.float32)
