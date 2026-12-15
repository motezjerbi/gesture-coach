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
    return align(_cost(a, b))


def align(cost):
    """DTW sur une matrice de cout quelconque (n, m) -> (cout moyen le long du chemin, chemin)."""
    D = _accumulate(cost)
    n, m = cost.shape
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        k = np.argmin([D[i-1, j-1], D[i-1, j], D[i, j-1]])
        i, j = (i-1, j-1) if k == 0 else (i-1, j) if k == 1 else (i, j-1)
    path.reverse()
    return D[n, m] / len(path), path


def open_end_coverage(cost, tol=0.0):
    """DTW a fin libre : quelle part de la sequence 2 (le prototype) la sequence 1
    couvre-t-elle vraiment ? Le cout de chaque fin possible j est normalise par (n + j)
    pour ne pas favoriser les fins precoces. Parmi les fins presque aussi bonnes que la
    meilleure (a `tol` pres), on garde la plus tardive : en cas de doute, on considere
    le geste complet. Retourne une fraction entre 0 et 1."""
    D = _accumulate(cost)
    n, m = cost.shape
    norm = D[n, 1:] / (n + np.arange(1, m + 1))
    ok = np.nonzero(norm <= norm.min() * (1 + tol))[0]
    return (int(ok.max()) + 1) / m


def best_window(cost):
    """DTW 'sous-sequence' : cost (m, n) entre un prototype (m images, a parcourir en entier)
    et une longue sequence (n images, debut et fin libres). Retourne (debut, fin) de la
    fenetre de la longue sequence qui correspond le mieux au prototype (fin exclue).
    Le cout de chaque fin possible est normalise par la longueur du chemin."""
    m, n = cost.shape
    D = np.full((m + 1, n + 1), np.inf)
    L = np.zeros((m + 1, n + 1))
    S = np.zeros((m + 1, n + 1), dtype=int)
    D[0, :] = 0
    S[0, :] = np.arange(n + 1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cands = ((D[i - 1, j - 1], L[i - 1, j - 1], S[i - 1, j - 1]),
                     (D[i - 1, j], L[i - 1, j], S[i - 1, j]),
                     (D[i, j - 1], L[i, j - 1], S[i, j - 1]))
            d, l, s = min(cands, key=lambda c: (c[0] + cost[i - 1, j - 1]) / (c[1] + 1))
            D[i, j], L[i, j], S[i, j] = d + cost[i - 1, j - 1], l + 1, s
    norm = D[m, 1:] / L[m, 1:]
    e = int(np.argmin(norm)) + 1
    return int(S[m, e]), e
