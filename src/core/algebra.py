import numpy as np


def approx(a: float, b: float, eps: float = 1e-6) -> bool:
    return abs(a - b) <= eps


def dot(u, v) -> float:
    # TODO: проверьте длины и верните sum(ui*vi)
    u = list(u)
    v = list(v)
    if len(u) != len(v):
        raise ValueError("dot: length mismatch")
    return float(sum(ui * vi for ui, vi in zip(u, v)))


def norm2(u) -> float:
    u = list(u)
    return (sum(ui * ui for ui in u)) ** 0.5


def cosine_similarity(u, v) -> float:
    d = dot(u, v)
    nu = norm2(u)
    nv = norm2(v)
    if nu == 0 or nv == 0:
        raise ValueError("consine_similarity: zero norm")
    return d / (nu * nv)


def matvec(X, w):
    X = np.asarray(X)
    w = np.asarray(w)
    if X.ndim != 2:
        raise ValueError("matvec: X must be 2D")
    if w.ndim != 1:
        raise ValueError("matvec: w must 1D")
    if X.shape[1] != w.shape[0]:
        raise ValueError("matvec: shape mismatch")

    return np.array([dot(row, w) for row in X], dtype=float)
