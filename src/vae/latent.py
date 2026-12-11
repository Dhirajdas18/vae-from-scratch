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
