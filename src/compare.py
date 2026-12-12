"""Alignement DTW entre deux sequences (T, 21, 3)."""
import numpy as np


def dtw(a, b):
    """Retourne (distance moyenne le long du chemin, chemin [(i, j), ...])."""
    A, B = a.reshape(len(a), -1), b.reshape(len(b), -1)
    cost = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2) / 21
    n, m = cost.shape
    D = np.full((n + 1, m + 1), np.inf); D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = cost[i-1, j-1] + min(D[i-1, j], D[i, j-1], D[i-1, j-1])
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        k = np.argmin([D[i-1, j-1], D[i-1, j], D[i, j-1]])
        i, j = (i-1, j-1) if k == 0 else (i-1, j) if k == 1 else (i, j-1)
    path.reverse()
    return D[n, m] / len(path), path
