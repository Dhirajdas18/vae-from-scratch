"""`vae report <topic>`: the numbers (docs/data/t<N>.json) and charts (docs/) behind the README."""

import json
from pathlib import Path

import numpy as np
import torch

from vae import data, judge, latent, train

N_DREAMS = 1000


def _agg(values) -> dict:
    v = np.asarray(values, float)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}


def _recon_loss(model, X) -> float:
    with torch.no_grad():
        return float(model.loss(torch.from_numpy(X)))


def topic1(out: Path = Path("docs"), seeds=range(5), charts: bool = True) -> dict:
    """Plain autoencoder: how well it rebuilds test pictures, and what the judge makes of decodes
    of random points from N(0, I) and from a Gaussian fitted to its own training codes."""
    s = data.splits()
    Xtr, Xte = s["train"][0], s["test"][0]
    jm = judge.get()
    rows = {"recon": [], "prior": [], "fitted": []}
    losses, code_std = [], []
    for seed in seeds:
        model, _ = train.get("ae", seed)
        Ztr = latent.encode(model, Xtr)
        mean, cov = latent.fit(Ztr)
        rng = np.random.default_rng(seed + 2000)
        prior = rng.standard_normal((N_DREAMS, Ztr.shape[1]))
        fitted = latent.sample(N_DREAMS, mean, cov, rng)
        losses.append(_recon_loss(model, Xte))
        code_std.append(Ztr.std(0).mean())
        for name, Z in (("recon", latent.encode(model, Xte)), ("prior", prior), ("fitted", fitted)):
            rows[name].append(judge.verdict(latent.decode(model, Z), jm))
    real = judge.verdict(Xte, jm)
    t1 = {
        "seeds": list(seeds),
        "judge_acc": judge.accuracy(jm, Xte, s["test"][1]),
        "recon_loss": _agg(losses),
        "code_std": _agg(code_std),
        "judge": {"real": {m: _agg([real[m]]) for m in ("sure", "spread")}}
        | {name: {m: _agg([r[m] for r in v]) for m in ("sure", "spread")}
           for name, v in rows.items()},
    }
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "t1.json").write_text(json.dumps(t1, indent=1))
    if charts:
        from vae import plots
        plots.topic1(out, seeds[0])
    return t1
