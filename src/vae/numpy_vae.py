"""The VAE's forward pass, loss and backpropagation by hand in NumPy, including the gradient through
the sampling step z = mu + eps * e^(logvar / 2). Tests only: same weights and same eps as PyTorch
give the same loss and gradients."""

import numpy as np

from vae.numpy_ae import _dense, bce_with_logits, sigmoid


def kl(mu: np.ndarray, logvar: np.ndarray) -> np.ndarray:
    """KL(N(mu, e^logvar) || N(0, 1)) per picture: 1/2 sum(mu^2 + e^logvar - 1 - logvar)."""
    return 0.5 * (mu**2 + np.exp(logvar) - 1 - logvar).sum(1)


def loss_grads(p: dict, x: np.ndarray, eps: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
    """Loss = (sum BCE + sum KL) / N, and its gradient for every weight."""
    n = len(x)
    a1 = _dense(p, "encoder.0", x)
    h1 = np.maximum(a1, 0)
    mu, lv = _dense(p, "mu", h1), _dense(p, "logvar", h1)
    s = np.exp(0.5 * lv)  # sigma
    z = mu + eps * s
    a2 = _dense(p, "decoder.0", z)
    h2 = np.maximum(a2, 0)
    logits = _dense(p, "decoder.2", h2)
    loss = (bce_with_logits(logits, x).sum() + kl(mu, lv).sum()) / n

    g = {}

    def layer(name, d, inp):  # weight/bias grads, then d loss / d input
        g[f"{name}.weight"] = d.T @ inp
        g[f"{name}.bias"] = d.sum(0)
        return d @ p[f"{name}.weight"]

    d = layer("decoder.2", (sigmoid(logits) - x) / n, h2)
    dz = layer("decoder.0", d * (a2 > 0), z)
    # z = mu + eps * e^(lv/2): dz/dmu = 1, dz/dlv = eps * sigma / 2; KL adds mu and (e^lv - 1) / 2
    dmu = dz + mu / n
    dlv = dz * eps * s / 2 + (np.exp(lv) - 1) / (2 * n)
    dh1 = layer("mu", dmu, h1) + layer("logvar", dlv, h1)
    layer("encoder.0", dh1 * (a1 > 0), x)
    return float(loss), {k: g[k] for k in p}
