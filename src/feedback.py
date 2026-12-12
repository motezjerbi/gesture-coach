"""Score et conseils par doigt, a partir d'un alignement DTW."""
import numpy as np
from src.compare import dtw

FINGERS = {"pouce": [1, 2, 3, 4], "index": [5, 6, 7, 8], "majeur": [9, 10, 11, 12],
           "annulaire": [13, 14, 15, 16], "auriculaire": [17, 18, 19, 20]}
TIPS = {"pouce": 4, "index": 8, "majeur": 12, "annulaire": 16, "auriculaire": 20}
PHASES = ["debut", "milieu", "fin"]


def to_score(d, good=0.10, bad=0.30):
    return float(np.clip(100 * (bad - d) / (bad - good), 0, 100))


def analyse(student, expert, good=0.10, bad=0.30):
    d, path = dtw(student, expert)
    i, j = np.array(path).T
    s, e = student[i], expert[j]
    phase = np.minimum((j * 3) // len(expert), 2)
    err = np.linalg.norm(s - e, axis=2)
    rows = []
    for f, idx in FINGERS.items():
        for p in range(3):
            m = phase == p
            if not m.any(): continue
            ext = (np.linalg.norm(s[m, TIPS[f]], axis=1) - np.linalg.norm(e[m, TIPS[f]], axis=1)).mean()
            rows.append((f, PHASES[p], err[m][:, idx].mean(), ext))
    rows.sort(key=lambda r: -r[2])
    tips = []
    for f, p, e_, ext in rows[:3]:
        sens = "trop tendu" if ext > 0 else "trop plie"
        tips.append(f"{f} {sens} en {p} de geste (erreur {e_:.2f})")
    return {"distance": d, "score": to_score(d, good, bad), "conseils": tips, "detail": rows}
