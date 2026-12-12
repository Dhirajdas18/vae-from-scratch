"""Files the lab loads: each seed-0 decoder (autoencoder, VAE at each beta, conditional VAE) as
base64 float16, and 2,000 test pictures' codes per model."""

import base64
import json
from pathlib import Path

import numpy as np
import torch

from vae import data, latent, train


def decoder_json(model) -> dict:
    return {k: {"shape": list(v.shape),
                "b64": base64.b64encode(v.numpy().astype("<f2").tobytes()).decode()}
            for k, v in model.decoder.state_dict().items()}


def decoder_state(w: dict) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(np.frombuffer(base64.b64decode(v["b64"]), "<f2")
                                .astype(np.float32).reshape(v["shape"])) for k, v in w.items()}


def map_json(Z: np.ndarray, y: np.ndarray, per_class: int = 200) -> dict:
    """The first per_class test pictures of each class (by test index): codes, labels, and the
    drawn range (0.5-99.5 percentile of all codes plus 5%, as in the README map)."""
    idx = np.sort(np.concatenate([np.flatnonzero(y == c)[:per_class] for c in range(10)]))
    lo, hi = np.percentile(Z, [0.5, 99.5], axis=0)
    pad = 0.05 * (hi - lo)
    return {"z": np.round(Z[idx], 3).tolist(), "label": y[idx].tolist(),
            "range": [[float(lo[i] - pad[i]), float(hi[i] + pad[i])] for i in range(2)]}


# file name, kind, beta: the plain VAE keeps its topic 2 file names
LAB_MODELS = [("ae", "ae", 1.0), ("vae", "vae", 1.0), ("vae-b0.5", "vae", 0.5),
              ("vae-b2", "vae", 2.0), ("vae-b4", "vae", 4.0), ("cvae", "cvae", 1.0)]


def write(out: Path = Path("site")) -> None:
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "weights").mkdir(parents=True, exist_ok=True)
    G = latent.grid()  # the README's 12x12 rule, shipped so the lab never re-derives it
    (out / "data" / "grid.json").write_text(json.dumps({"n": 12, "z": np.round(G, 6).tolist()}))
    Xte, yte = data.splits()["test"]
    for name, kind, beta in LAB_MODELS:  # seed 0 always (fixed rule); VAE maps place pictures at mu
        model, _ = train.get(kind, 0, beta=beta)
        (out / "weights" / f"{name}-s0.json").write_text(json.dumps(decoder_json(model)))
        (out / "data" / f"map-{name}.json").write_text(
            json.dumps(map_json(latent.encode(model, Xte, yte if kind == "cvae" else None), yte)))
