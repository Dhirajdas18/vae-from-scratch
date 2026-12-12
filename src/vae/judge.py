"""The judge: a separate classifier trained once on real training pictures, then frozen.

It never sees decoded pictures in training. Shown a set of pictures, it says how many it would call
a clear piece of clothing (top probability >= 0.90) and how its calls spread over the 10 classes.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vae import data, train

SETTINGS = {"layers": [784, 256, 256, 10], "epochs": 10, "batch": 128, "lr": 1e-3,
            "split": data.SPLIT, "seed": 0}


def build() -> nn.Module:
    return nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                         nn.Linear(256, 10))


def _loss(model, x, y):
    return F.cross_entropy(model(x), y)


def accuracy(model: nn.Module, X: np.ndarray, y: np.ndarray) -> float:
    with torch.no_grad():
        return float((model(torch.from_numpy(X)).argmax(1).numpy() == y).mean())


def get() -> nn.Module:
    path = train.RUNS / f"judge-{train.cache_key('judge', **SETTINGS)}.pt"
    model = build()
    if path.exists():
        model.load_state_dict(torch.load(path, weights_only=True)["state"])
        return model.eval()
    s = data.splits()
    torch.manual_seed(SETTINGS["seed"])
    hist = train.fit(model, _loss, s["train"], s["val"], SETTINGS["seed"], SETTINGS["epochs"],
                     SETTINGS["batch"], SETTINGS["lr"])
    model.eval()
    hist["val_acc"] = accuracy(model, *s["val"])
    train.save(path, model, hist)
    return model


def summary(P: np.ndarray) -> dict:
    """P (N, 10) probabilities -> share >= 0.90 sure, entropy (nats) of the calls' class
    histogram (0 = all one class, ln 10 = evenly spread), and the counts."""
    counts = np.bincount(P.argmax(1), minlength=10)
    q = counts[counts > 0] / len(P)
    return {"sure": float((P.max(1) >= 0.9).mean()), "spread": float(-(q * np.log(q)).sum() + 0.0),
            "counts": counts.tolist()}


def probs(X: np.ndarray, model: nn.Module | None = None) -> np.ndarray:
    """(N, 10) class probabilities for pictures X."""
    model = model or get()
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(np.asarray(X, np.float32))), 1).numpy()


def verdict(X: np.ndarray, model: nn.Module | None = None) -> dict:
    return summary(probs(X, model))
