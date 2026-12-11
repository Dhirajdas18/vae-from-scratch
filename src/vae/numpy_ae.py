"""The autoencoder's forward pass, loss and backpropagation by hand in NumPy.

Used only to check PyTorch's autograd (tests): same weights in, same loss and gradients out.
Weights are W (out, in) and b (out,), named as in PyTorch's state_dict.
"""

import numpy as np

KEYS = ("encoder.0", "encoder.2", "decoder.0", "decoder.2")


def params(model) -> dict[str, np.ndarray]:
    return {k: v.detach().double().numpy().copy() for k, v in model.state_dict().items()}


def _dense(p, name, a):
    return a @ p[f"{name}.weight"].T + p[f"{name}.bias"]


def forward(p: dict, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(codes z (N, latent), logits (N, 784))."""
    z = _dense(p, "encoder.2", np.maximum(_dense(p, "encoder.0", x), 0))
    return z, _dense(p, "decoder.2", np.maximum(_dense(p, "decoder.0", z), 0))


def bce_with_logits(logits: np.ndarray, x: np.ndarray) -> np.ndarray:
    """-[x log s(l) + (1 - x) log(1 - s(l))] = max(l, 0) - l x + log(1 + e^-|l|): no overflow."""
    return np.maximum(logits, 0) - logits * x + np.log1p(np.exp(-np.abs(logits)))


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.tanh(0.5 * logits))


def loss_grads(p: dict, x: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
    """Loss = BCE summed over pixels and pictures / N, and its gradient for every weight."""
    n = len(x)
    a1 = _dense(p, "encoder.0", x)
    h1 = np.maximum(a1, 0)
    z = _dense(p, "encoder.2", h1)
    a2 = _dense(p, "decoder.0", z)
    h2 = np.maximum(a2, 0)
    logits = _dense(p, "decoder.2", h2)
    loss = bce_with_logits(logits, x).sum() / n

    g = {}
    d = (sigmoid(logits) - x) / n  # d loss / d logits
    for name, inp, pre in (("decoder.2", h2, a2), ("decoder.0", z, None),
                           ("encoder.2", h1, a1), ("encoder.0", x, None)):
        g[f"{name}.weight"] = d.T @ inp
        g[f"{name}.bias"] = d.sum(0)
        d = d @ p[f"{name}.weight"]  # back through the layer
        if pre is not None:
            d = d * (pre > 0)  # back through the ReLU in front of it
    return float(loss), {k: g[k] for k in p}
