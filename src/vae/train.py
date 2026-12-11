"""Mini-batch training on CPU with Adam, and a weight cache in runs/ keyed by settings and seed."""

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path

import torch

from vae import data, models

SETTINGS = {"epochs": 15, "batch": 128, "lr": 1e-3, "latent": 2, "split": data.SPLIT,
            "loss": "bce-logits sum / n"}
RUNS = Path(os.environ.get("VAE_RUNS", "runs"))
MODELS = {"ae": models.AE, "vae": models.VAE}


def cache_key(kind: str, **settings) -> str:
    blob = json.dumps({"kind": kind, **settings}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:8]


def fit(model: torch.nn.Module, loss: Callable, train_xy: tuple, val_xy: tuple, seed: int,
        epochs: int, batch: int, lr: float) -> dict[str, list[float]]:
    """Adam on mini-batches, shuffled from torch.Generator(seed + 1000). loss(model, x, y) is the
    batch mean. Returns per-epoch mean training loss and validation loss."""
    X, y = (torch.from_numpy(a) for a in train_xy)
    Xv, yv = (torch.from_numpy(a) for a in val_xy)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed + 1000)
    hist = {"train": [], "val": []}
    for _ in range(epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(X), generator=gen).split(batch):
            value = loss(model, X[idx], y[idx])
            opt.zero_grad()
            value.backward()
            opt.step()
            total += value.item() * len(idx)
        hist["train"].append(total / len(X))
        model.eval()
        with torch.no_grad():
            hist["val"].append(loss(model, Xv, yv).item())
    return hist


def _loss(model, x, _y):
    return model.loss(x)  # VAE: one fresh eps per picture from torch's global generator


def train(kind: str = "ae", seed: int = 0, epochs: int = SETTINGS["epochs"],
          limit: int | None = None) -> tuple[torch.nn.Module, dict]:
    if kind not in MODELS:
        raise ValueError(f"unknown kind {kind!r}")
    s = data.splits()
    tr, va = (tuple(a[:limit] for a in s[k]) for k in ("train", "val"))
    torch.manual_seed(seed)
    model = MODELS[kind](SETTINGS["latent"])
    hist = fit(model, _loss, tr, va, seed, epochs, SETTINGS["batch"], SETTINGS["lr"])
    return model.eval(), hist


def save(path: Path, model: torch.nn.Module, hist: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.part")
    torch.save({"state": model.state_dict(), "history": hist}, tmp)
    tmp.replace(path)  # a half-written file never looks like a finished run


def get(kind: str = "ae", seed: int = 0, epochs: int = SETTINGS["epochs"]
        ) -> tuple[torch.nn.Module, dict]:
    path = RUNS / f"{kind}-s{seed}-{cache_key(kind, **{**SETTINGS, 'epochs': epochs})}.pt"
    if path.exists():
        saved = torch.load(path, weights_only=True)
        model = MODELS[kind](SETTINGS["latent"])
        model.load_state_dict(saved["state"])
        return model.eval(), saved["history"]
    model, hist = train(kind, seed, epochs)
    save(path, model, hist)
    return model, hist

