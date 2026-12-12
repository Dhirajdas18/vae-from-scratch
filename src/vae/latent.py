"""Moving between pictures and codes: encode, fit a Gaussian to codes, sample from it, decode."""

import numpy as np
import torch


def encode(model, X: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model.encode(torch.from_numpy(np.asarray(X, np.float32))).numpy()


def decode(model, Z: np.ndarray) -> np.ndarray:
    """Codes -> pictures in [0, 1] (sigmoid of the decoder's logits)."""
    with torch.no_grad():
        return torch.sigmoid(model.decode(torch.from_numpy(np.asarray(Z, np.float32)))).numpy()


def fit(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean (d,) and covariance (d, d) of the codes."""
    return Z.mean(0), np.atleast_2d(np.cov(Z, rowvar=False))


def sample(n: int, mean: np.ndarray, cov: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """n draws from N(mean, cov). Via eigh, so a flat (singular) covariance still works."""
    w, V = np.linalg.eigh(cov)
    return mean + (rng.standard_normal((n, len(mean))) * np.sqrt(np.clip(w, 0, None))) @ V.T


def grid(n: int = 12, lo: float = 0.05, hi: float = 0.95) -> np.ndarray:
    """The fixed n x n grid of codes at standard-normal quantiles, as (n*n, 2) in reading order:
    row 0 is the largest z2 (top), column 0 the smallest z1 (left)."""
    from statistics import NormalDist

    q = np.array([NormalDist().inv_cdf(p) for p in np.linspace(lo, hi, n)])
    z1, z2 = np.meshgrid(q, q[::-1])
    return np.stack([z1.ravel(), z2.ravel()], 1)


def nearest(A: np.ndarray, B: np.ndarray, chunk: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """For each row of A, the index of and Euclidean distance to its nearest row of B.
    |a - b|^2 = |a|^2 - 2 a.b + |b|^2 in float64, chunked over A
    (one 500 x 55,000 float64 block = 220 MB, updated in place; plus B as float64, 345 MB)."""
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    bb = (B**2).sum(1)
    idx, dist = [], []
    for s in range(0, len(A), chunk):
        a = A[s:s + chunk]
        d2 = a @ B.T
        d2 *= -2
        d2 += (a**2).sum(1)[:, None]
        d2 += bb
        i = d2.argmin(1)
        idx.append(i)
        dist.append(np.sqrt(np.clip(d2[np.arange(len(a)), i], 0, None)))  # rounding can dip below 0
    return np.concatenate(idx), np.concatenate(dist)


def walk(a: np.ndarray, b: np.ndarray, k: int) -> np.ndarray:
    """k evenly spaced points on the straight line from code a to code b, both ends included."""
    t = np.linspace(0, 1, k)[:, None]
    return (1 - t) * a + t * b


def jump_share(X: np.ndarray) -> float:
    """The biggest step between neighbouring pictures, as a share of the whole path's pixel change:
    1 / (k - 1) when the picture changes evenly, 1 when it changes all at once (0 if it never
    changes)."""
    steps = np.linalg.norm(np.diff(np.asarray(X, np.float64), axis=0), axis=1)
    total = steps.sum()
    return float(steps.max() / total) if total > 0 else 0.0
