"""Alignement DTW entre deux sequences (T, 21, 3)."""
import numpy as np


def _cost(a, b):
    A, B = a.reshape(len(a), -1), b.reshape(len(b), -1)
    return np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2) / 21


def _accumulate(cost):
    """Matrice cumulee D, calculee par anti-diagonales (vectorise)."""
    n, m = cost.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0
    for s in range(2, n + m + 1):          # s = i + j
        i = np.arange(max(1, s - m), min(n, s - 1) + 1)
        j = s - i
        D[i, j] = cost[i - 1, j - 1] + np.minimum(np.minimum(D[i - 1, j], D[i, j - 1]), D[i - 1, j - 1])
    return D


def dtw(a, b):
    """Retourne (distance moyenne le long du chemin, chemin [(i, j), ...])."""
    D = _accumulate(_cost(a, b))
    n, m = len(a), len(b)
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        k = np.argmin([D[i-1, j-1], D[i-1, j], D[i, j-1]])
        i, j = (i-1, j-1) if k == 0 else (i-1, j) if k == 1 else (i, j-1)
    path.reverse()
    return D[n, m] / len(path), path
