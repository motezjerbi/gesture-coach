"""Images expert vs eleve."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.compare import dtw
from src.feedback import FINGERS, rotate_to

BONES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),
         (9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]


def draw_hand(ax, pts, color, label):
    for a, b in BONES:
        ax.plot(pts[[a, b], 0], pts[[a, b], 1], color=color, lw=2, alpha=.8)
    ax.scatter(pts[:, 0], pts[:, 1], c=color, s=12, label=label)


def compare_figure(student, expert, title, out_path, score=None):
    _, path = dtw(student, expert)
    i, j = np.array(path).T
    s, e = student[i], expert[j]
    s, _ = rotate_to(s, e)
    fig = plt.figure(figsize=(12, 7))
    for c, (name, t) in enumerate(zip(["debut", "milieu", "fin"],
                                      [0, len(path) // 2, len(path) - 1])):
        ax = fig.add_subplot(2, 3, c + 1)
        draw_hand(ax, e[t], "tab:blue", "expert")
        draw_hand(ax, s[t], "tab:red", "eleve")
        ax.invert_yaxis(); ax.set_aspect("equal"); ax.set_title(name); ax.set_xticks([]); ax.set_yticks([])
        if c == 0: ax.legend(loc="lower left", fontsize=8)
    ax = fig.add_subplot(2, 1, 2)
    err = np.linalg.norm(s - e, axis=2)
    x = np.linspace(0, 100, len(path))
    for f, idx in FINGERS.items():
        ax.plot(x, err[:, idx].mean(1), label=f)
    ax.set_xlabel("progression du geste (%)"); ax.set_ylabel("erreur")
    ax.legend(ncol=5, fontsize=8); ax.grid(alpha=.3)
    fig.suptitle(title + (f"  |  score {score:.0f}/100" if score is not None else ""))
    fig.tight_layout(); fig.savefig(out_path, dpi=110); plt.close(fig)
