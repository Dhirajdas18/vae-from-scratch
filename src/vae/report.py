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


def _elbo_parts(model, X, seed: int) -> tuple[float, float]:
    """Test (reconstruction, KL) per picture, one eps per picture from Generator(seed + 3000)."""
    eps = torch.randn(len(X), model.mu.out_features,
                      generator=torch.Generator().manual_seed(seed + 3000))
    with torch.no_grad():
        rec, kl = model.parts(torch.from_numpy(X), eps)
    return float(rec), float(kl)


def topic2(out: Path = Path("docs"), seeds=range(5), charts: bool = True) -> dict:
    """The VAE: test ELBO split into reconstruction and KL, beside the autoencoder's reconstruction;
    how spread out the codes are; and the seed-0 validation curve out to 30 epochs."""
    s = data.splits()
    Xtr, Xte = s["train"][0], s["test"][0]
    v = {k: [] for k in ("elbo", "rec", "kl", "sigma", "code_std")}
    a = {"rec": [], "code_std": []}
    for seed in seeds:
        vae, _ = train.get("vae", seed)
        rec, kl = _elbo_parts(vae, Xte, seed)
        with torch.no_grad():
            mu, logvar = (t.numpy() for t in vae.stats(torch.from_numpy(Xtr)))
        v["elbo"].append(rec + kl)
        v["rec"].append(rec)
        v["kl"].append(kl)
        v["sigma"].append(np.exp(0.5 * logvar).mean())
        v["code_std"].append(mu.std(0).mean())
        ae, _ = train.get("ae", seed)
        a["rec"].append(_recon_loss(ae, Xte))
        a["code_std"].append(latent.encode(ae, Xtr).std(0).mean())
    _, hist = train.get("vae", seeds[0], epochs=30)
    val = hist["val"]
    best = int(np.argmin(val))
    t2 = {
        "seeds": list(seeds),
        "vae": {k: _agg(x) for k, x in v.items()},
        "ae": {k: _agg(x) for k, x in a.items()},
        "curve": {"seed": seeds[0], "train": hist["train"], "val": val, "val_at_15": val[14],
                  "best_epoch": best + 1, "best_val": val[best], "gap": val[14] - val[best]},
    }
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "t2.json").write_text(json.dumps(t2, indent=1))
    if charts:
        from vae import plots
        plots.topic2(out, t2)
    return t2


def topic3(out: Path = Path("docs"), seeds=range(5), charts: bool = True) -> dict:
    """Dreaming: what the judge makes of VAE decodes (rebuilt, random N(0, I) points, the fixed
    12x12 grid) and of the autoencoder's grid; and whether decodes are near-copies of training
    pictures, against how near a real unseen (test) picture gets."""
    s = data.splits()
    Xtr, Xte = s["train"][0], s["test"][0]
    jm = judge.get()
    G = latent.grid()
    _, ref = latent.nearest(Xte, Xtr)
    p5 = float(np.percentile(ref, 5))
    rows = {k: [] for k in ("vae_recon", "vae_prior", "vae_grid", "ae_grid")}
    # rebuilt test pictures cannot be copies of training ones: they show what blur alone does
    copies = {k: {"median": [], "close": [], "min": []}
              for k in ("vae_recon", "vae_grid", "vae_prior")}
    for seed in seeds:
        vae, _ = train.get("vae", seed)
        ae, _ = train.get("ae", seed)
        prior = np.random.default_rng(seed + 2000).standard_normal((N_DREAMS, 2))  # = topic 1's
        pics = {"vae_recon": latent.decode(vae, latent.encode(vae, Xte)),
                "vae_prior": latent.decode(vae, prior),
                "vae_grid": latent.decode(vae, G),
                "ae_grid": latent.decode(ae, G)}
        for k, X in pics.items():
            rows[k].append(judge.verdict(X, jm))
        for k in copies:
            _, d = latent.nearest(pics[k], Xtr)
            copies[k]["median"].append(np.median(d))
            copies[k]["close"].append((d < p5).mean())
            copies[k]["min"].append(d.min())
    t3 = {
        "seeds": list(seeds),
        "judge": {k: {m: _agg([r[m] for r in v]) for m in ("sure", "spread")}
                  for k, v in rows.items()},
        "copies": {"reference": {"median": float(np.median(ref)), "p5": p5,
                                 "min": float(ref.min())}}
        | {k: {m: _agg(v) for m, v in c.items()} for k, c in copies.items()},
    }
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "t3.json").write_text(json.dumps(t3, indent=1))
    if charts:
        from vae import plots
        plots.topic3(out, seeds[0])
    return t3
