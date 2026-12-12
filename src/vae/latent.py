"""Moving between pictures and codes: encode, fit a Gaussian to codes, sample from it, decode."""

import math

import numpy as np
import torch
import torch.nn.functional as F


def _cls(y, n: int) -> tuple:
    """No class: no extra argument. A class (one, or one per row): an int64 tensor of n labels."""
    if y is None:
        return ()
    return (torch.from_numpy(np.broadcast_to(np.asarray(y, np.int64), n).copy()),)


def encode(model, X: np.ndarray, y=None) -> np.ndarray:
    """Pictures -> codes (mu for a VAE). y: the classes, for the conditional VAE only."""
    with torch.no_grad():
        return model.encode(torch.from_numpy(np.asarray(X, np.float32)), *_cls(y, len(X))).numpy()


def decode(model, Z: np.ndarray, y=None) -> np.ndarray:
    """Codes -> pictures in [0, 1] (sigmoid of the decoder's logits). y: the class to draw (one
    for all, or one per code), for the conditional VAE only."""
    with torch.no_grad():
        return torch.sigmoid(model.decode(torch.from_numpy(np.asarray(Z, np.float32)),
                                          *_cls(y, len(Z)))).numpy()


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


def log_likelihood(model, X: np.ndarray, k: int, gen: torch.Generator, chunk: int = 200
                   ) -> np.ndarray:
    """log p(x) per picture, estimated by importance sampling with k codes from q(z|x):
    log (1/k) sum_k p(x|z_k) p(z_k) / q(z_k|x). Never above the true log p(x) on average, and
    tighter as k grows (k = 1 is the one-sample ELBO). log p(x|z) is minus the summed BCE, the
    same score the training loss uses. Chunks of 200 x k decodes (k = 100: 63 MB). eps is drawn
    chunk by chunk from gen, so the exact numbers depend on the chunk size as well as the seed."""
    log2pi = math.log(2 * math.pi)
    out = []
    with torch.no_grad():
        for s in range(0, len(X), chunk):
            x = torch.from_numpy(np.asarray(X[s:s + chunk], np.float32))
            mu, lv = model.stats(x)
            eps = torch.randn(k, *mu.shape, generator=gen)
            z = mu + eps * (0.5 * lv).exp()
            logits = model.decode(z)
            lpx = -F.binary_cross_entropy_with_logits(logits, x.expand_as(logits),
                                                      reduction="none").sum(-1)
            lpz = -0.5 * (z**2 + log2pi).sum(-1)
            lqz = -0.5 * (eps**2 + log2pi + lv).sum(-1)  # (z - mu) / sigma = eps
            w = (lpx + lpz - lqz).double()
            out.append((torch.logsumexp(w, 0) - math.log(k)).numpy())
    return np.concatenate(out)


def used_axes(mu: np.ndarray, floor: float = 0.01) -> int:
    """Axes whose code mu moves across pictures (variance above floor): "active units"
    (Burda et al. 2016). An axis below it says the same thing for every picture."""
    return int((np.asarray(mu).var(0) > floor).sum())


def pca2(Z: np.ndarray) -> tuple[np.ndarray, float]:
    """The codes projected on their 2 directions of largest variance, and the share of the total
    variance those 2 keep. Signs fixed so each direction's largest weight is positive."""
    C = Z - Z.mean(0)
    _, S, Vt = np.linalg.svd(C, full_matrices=False)
    V = Vt[:2].T * np.sign(Vt[:2][np.arange(2), np.abs(Vt[:2]).argmax(1)])
    return C @ V, float((S[:2] ** 2).sum() / (S**2).sum())
