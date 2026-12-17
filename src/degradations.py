"""Degradations controlees d'un geste (T, 21, 3) deja normalise.

Idee : on part d'un bon geste et on l'abime d'une quantite CONNUE (en degres,
en facteur de vitesse, en amplitude de tremblement...). Un bon score doit :
  - baisser quand on ajoute une FAUTE, et d'autant plus que la faute est grande ;
  - rester stable face a une NUISANCE (camera, vitesse globale, bruit capteur),
    qui ne dit rien sur la qualite du geste.

Chaque degradation est une fonction f(seq, severite, rng) -> nouvelle sequence.
La severite 0 rend toujours le geste intact.
"""
import numpy as np

FINGER_CHAINS = {"pouce": [1, 2, 3, 4], "index": [5, 6, 7, 8], "majeur": [9, 10, 11, 12],
                 "annulaire": [13, 14, 15, 16], "auriculaire": [17, 18, 19, 20]}


# ---------- sequences avec emplacement ----------
# Une sequence peut avoir 22 points : les 21 de la main (poignet a l'origine) + un 22e point
# (x, y, 0) = emplacement du poignet par rapport aux epaules. Les degradations qui ne
# concernent que la forme de la main (flexion, rotation autour du poignet, taille, camera
# penchee : l'emplacement est exprime dans le repere des epaules) laissent ce point intact.

def _hand_only(fn):
    def wrapped(seq, *a, **kw):
        if seq.shape[1] == 21:
            return fn(seq, *a, **kw)
        out = seq.copy()
        out[:, :21] = fn(seq[:, :21], *a, **kw)
        return out
    wrapped.__name__, wrapped.__doc__ = fn.__name__, fn.__doc__
    return wrapped


# ---------- outils geometriques ----------

def _rodrigues(v, axis, theta):
    """Tourne les vecteurs v (..., 3) autour de axis (..., 3, unitaire) d'un angle theta."""
    c, s = np.cos(theta), np.sin(theta)
    return v * c + np.cross(axis, v) * s + axis * np.sum(axis * v, -1, keepdims=True) * (1 - c)


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def _resample(seq, n_out):
    """Reechantillonne la sequence dans le temps (interpolation lineaire)."""
    t_in = np.linspace(0, 1, len(seq))
    t_out = np.linspace(0, 1, max(2, int(round(n_out))))
    flat = seq.reshape(len(seq), -1)
    out = np.stack([np.interp(t_out, t_in, flat[:, k]) for k in range(flat.shape[1])], 1)
    return out.reshape(len(t_out), *seq.shape[1:]).astype(seq.dtype)


def rotation_matrix(axis, degrees):
    axis = _unit(np.asarray(axis, float))
    th = np.radians(degrees)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


# ---------- FAUTES (le score doit baisser) ----------

def signed_bends(seq, finger):
    """Angles signes (T, 3) aux 3 articulations d'un doigt, autour de l'axe lateral
    (normale de la paume x os qui arrive). Le signe distingue plier d'un cote ou de l'autre."""
    seq = np.asarray(seq, dtype=np.float64)
    normal = _unit(np.cross(seq[:, 5] - seq[:, 0], seq[:, 17] - seq[:, 0]))
    chain = [0] + FINGER_CHAINS[finger]
    bones = [seq[:, chain[k + 1]] - seq[:, chain[k]] for k in range(4)]
    out = []
    for k in range(3):
        lateral = _unit(np.cross(normal, bones[k]))
        sin = np.sum(np.cross(bones[k], bones[k + 1]) * lateral, -1)
        out.append(np.arctan2(sin, np.sum(bones[k] * bones[k + 1], -1)))
    return np.stack(out, 1)


@_hand_only
def finger_flexion(seq, degrees, rng=None, finger="index", sign=None):
    """Plie un doigt de `degrees` en plus (reparti sur ses 3 articulations).

    La rotation se fait autour de l'axe lateral de chaque articulation : seule la
    flexion change, les longueurs des os sont conservees. 'Plier plus' = dans le sens
    ou le doigt est deja plie (signe force par `sign` = +1 / -1 si besoin).
    """
    if degrees == 0:
        return seq.copy()
    out = seq.astype(np.float64).copy()
    chain = FINGER_CHAINS[finger]
    if sign is None:
        sign = 1.0 if signed_bends(out, finger).sum() >= 0 else -1.0
    palm_n = _unit(np.cross(out[:, 5] - out[:, 0], out[:, 17] - out[:, 0]))
    step = sign * np.radians(degrees) / 3
    for k in range(3):
        pivot = out[:, chain[k]]
        parent = out[:, 0] if k == 0 else out[:, chain[k - 1]]
        axis = _unit(np.cross(palm_n, pivot - parent))   # axe lateral de l'articulation
        for j in chain[k + 1:]:
            out[:, j] = pivot + _rodrigues(out[:, j] - pivot, axis, np.full((len(out), 1), step))
    return out.astype(seq.dtype)


@_hand_only
def wrist_rotation(seq, degrees, rng=None, axis=(0, 1, 0)):
    """Main tournee (erreur d'orientation) autour du poignet. Par defaut : axe vertical."""
    return (seq @ rotation_matrix(axis, degrees).T).astype(seq.dtype)


def tremor(seq, amplitude, rng=None, freq_frames=6.0):
    """Tremblement : oscillation lente et lisse de la main (amplitude en taille de main)."""
    if amplitude == 0:
        return seq.copy()
    rng = np.random.default_rng(rng)
    T = len(seq)
    t = np.arange(T)
    phase = rng.uniform(0, 2 * np.pi, size=seq.shape[1:])
    direction = _unit(rng.normal(size=3))
    wobble = np.sin(2 * np.pi * t[:, None, None] / freq_frames + phase[None]) * 0.3
    common = np.sin(2 * np.pi * t / freq_frames)[:, None, None] * direction
    return (seq + amplitude * (common + wobble)).astype(seq.dtype)


def amplitude_loss(seq, fraction, rng=None):
    """Geste trop petit : chaque pose se rapproche de la pose moyenne (fraction 0..1)."""
    mean = seq.mean(0, keepdims=True)
    return (seq + fraction * (mean - seq)).astype(seq.dtype)


def hesitation(seq, fraction, rng=None):
    """Hesitation : le geste se fige au milieu pendant `fraction` de sa duree."""
    n = int(round(fraction * len(seq)))
    if n == 0:
        return seq.copy()
    mid = len(seq) // 2
    return np.concatenate([seq[:mid], np.repeat(seq[mid:mid + 1], n, 0), seq[mid:]])


def truncation(seq, fraction, rng=None):
    """Geste inacheve : il manque la derniere `fraction` du mouvement."""
    keep = max(2, int(round((1 - fraction) * len(seq))))
    return seq[:keep].copy()


# ---------- NUISANCES (le score doit rester stable) ----------

def speed(seq, factor, rng=None):
    """Vitesse globale : factor 2 = deux fois plus rapide. (severite = log2 du facteur)"""
    return _resample(seq, len(seq) / factor)


@_hand_only
def scale(seq, factor, rng=None):
    """Main plus grande ou plus petite (distance a la camera)."""
    return (seq * factor).astype(seq.dtype)


@_hand_only
def camera_roll(seq, degrees, rng=None):
    """Camera penchee : rotation dans le plan de l'image."""
    return wrist_rotation(seq, degrees, axis=(0, 0, 1))


def frame_drop(seq, fraction, rng=None):
    """Detecteur qui rate des images au hasard (on les retire)."""
    if fraction == 0:
        return seq.copy()
    rng = np.random.default_rng(rng)
    keep = rng.random(len(seq)) >= fraction
    keep[[0, -1]] = True
    return seq[keep].copy()


def jitter(seq, sigma, rng=None):
    """Bruit de mesure independant sur chaque point (sigma en taille de main)."""
    rng = np.random.default_rng(rng)
    return (seq + rng.normal(0, sigma, seq.shape)).astype(seq.dtype)


# ---------- catalogue du banc d'essai ----------
# nom -> (fonction, kwargs, severites, type, unite)
CATALOG = {
    "flexion_index":   (finger_flexion, {"finger": "index"}, [0, 10, 20, 30, 45, 60], "faute", "degres"),
    "flexion_majeur":  (finger_flexion, {"finger": "majeur"}, [0, 10, 20, 30, 45, 60], "faute", "degres"),
    "flexion_pouce":   (finger_flexion, {"finger": "pouce"}, [0, 10, 20, 30, 45, 60], "faute", "degres"),
    "rotation_main":   (wrist_rotation, {}, [0, 10, 20, 30, 45, 60], "faute", "degres"),
    "tremblement":     (tremor, {}, [0, 0.02, 0.05, 0.1, 0.15, 0.2], "faute", "taille de main"),
    "geste_trop_petit": (amplitude_loss, {}, [0, 0.1, 0.2, 0.4, 0.6, 0.8], "faute", "fraction"),
    "hesitation":      (hesitation, {}, [0, 0.1, 0.2, 0.4, 0.6, 0.8], "faute", "fraction de duree"),
    "inacheve":        (truncation, {}, [0, 0.1, 0.2, 0.3, 0.4, 0.5], "faute", "fraction coupee"),
    "vitesse":         (speed, {}, [1, 0.5, 0.75, 1.5, 2.0], "nuisance", "facteur"),
    "echelle":         (scale, {}, [1, 0.7, 0.85, 1.2, 1.5], "nuisance", "facteur"),
    "camera_penchee":  (camera_roll, {}, [0, 5, 10, 20, 30], "nuisance", "degres"),
    "images_perdues":  (frame_drop, {}, [0, 0.1, 0.2, 0.3, 0.5], "nuisance", "fraction"),
    "bruit_capteur":   (jitter, {}, [0, 0.005, 0.01, 0.02], "nuisance", "taille de main"),
}


def apply(name, seq, severity, rng=None):
    fn, kw, *_ = CATALOG[name]
    return fn(seq, severity, rng, **kw)
