"""`vae report <topic>`: the numbers (docs/data/t<N>.json) and charts (docs/) behind the README."""

import json
from itertools import combinations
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


def _elbo_parts(model, X, seed: int, y=None) -> tuple[float, float]:
    """Test (reconstruction, KL) per picture, one eps per picture from Generator(seed + 3000).
    y: the classes, for the conditional VAE."""
    eps = torch.randn(len(X), model.mu.out_features,
                      generator=torch.Generator().manual_seed(seed + 3000))
    cls = () if y is None else (torch.from_numpy(np.asarray(y, np.int64)),)
    with torch.no_grad():
        rec, kl = model.parts(torch.from_numpy(X), *cls, eps=eps)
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


BETAS = (0.5, 1.0, 2.0, 4.0)
WALK_K = 48
# chart pairs: T-shirt-Ankle boot, Trouser-Bag, Sandal-Sneaker, Pullover-Dress
CHART_PAIRS = ((0, 9), (1, 8), (5, 7), (2, 3))


def first_per_class(y: np.ndarray) -> np.ndarray:
    """Test index of the first picture of each class: the walks' fixed end points."""
    return np.array([np.flatnonzero(y == c)[0] for c in range(10)])


def _walks(model, X10: np.ndarray, jm, k: int = WALK_K) -> dict:
    """Straight walks between the codes of every pair of the 10 end pictures (45 walks): the
    share of in-between frames the judge is >= 90% sure of, and the mean biggest-jump share."""
    Z = latent.encode(model, X10)
    inner, jumps = [], []
    for a, b in combinations(range(10), 2):
        pics = latent.decode(model, latent.walk(Z[a], Z[b], k))
        inner.append(pics[1:-1])
        jumps.append(latent.jump_share(pics))
    # every walk has k - 2 inner frames, so the pooled share = the mean of per-walk shares
    return {"sure": judge.verdict(np.concatenate(inner), jm)["sure"], "jump": float(np.mean(jumps))}


def topic4(out: Path = Path("docs"), seeds=range(5), charts: bool = True) -> dict:
    """Walks between real clothes, and the beta knob: for each beta, the test ELBO (scored at
    beta 1) split into rebuild and KL, how spread the codes are, what the judge makes of N(0, I)
    dreams, and how walks between the first test picture of each class behave."""
    s = data.splits()
    Xtr, Xte, yte = s["train"][0], s["test"][0], s["test"][1]
    jm = judge.get()
    X10 = Xte[first_per_class(yte)]
    t = np.linspace(0, 1, WALK_K)[1:-1, None]
    fades = [(1 - t) * X10[a] + t * X10[b] for a, b in combinations(range(10), 2)]
    vae_rows, per_seed = {}, {}
    for beta in BETAS:
        v = {k: [] for k in ("elbo", "rec", "kl", "code_std", "sure", "spread",
                             "walk_sure", "walk_jump")}
        kl_axis = []
        for seed in seeds:
            model, _ = train.get("vae", seed, beta=beta)
            rec, kl = _elbo_parts(model, Xte, seed)
            with torch.no_grad():
                mu_te, lv_te = model.stats(torch.from_numpy(Xte))
                kl_axis.append((0.5 * (mu_te**2 + lv_te.exp() - 1 - lv_te)).mean(0).numpy())
            prior = np.random.default_rng(seed + 2000).standard_normal((N_DREAMS, 2))  # = topic 1's
            dream = judge.verdict(latent.decode(model, prior), jm)
            w = _walks(model, X10, jm)
            for k, x in (("elbo", rec + kl), ("rec", rec), ("kl", kl),
                         ("code_std", latent.encode(model, Xtr).std(0).mean()),
                         ("sure", dream["sure"]), ("spread", dream["spread"]),
                         ("walk_sure", w["sure"]), ("walk_jump", w["jump"])):
                v[k].append(x)
        per_seed[beta] = v
        vae_rows[str(beta)] = {k: _agg(x) for k, x in v.items()} | {
            "kl_axis": [_agg(a) for a in np.array(kl_axis).T]}
    ae = {"walk_sure": [], "walk_jump": []}
    for seed in seeds:
        w = _walks(train.get("ae", seed)[0], X10, jm)
        ae["walk_sure"].append(w["sure"])
        ae["walk_jump"].append(w["jump"])
    t4 = {
        "seeds": list(seeds), "betas": list(BETAS), "walk_k": WALK_K, "pairs": len(fades),
        "vae": vae_rows,
        "ae": {k: _agg(x) for k, x in ae.items()},
        # paired by seed: same seed, same end pictures, VAE (beta 1) against autoencoder
        "vae_more_even_seeds": int(np.sum(np.array(per_seed[1.0]["walk_jump"])
                                          < np.array(ae["walk_jump"]))),
        "ae_surer_seeds": int(np.sum(np.array(ae["walk_sure"])
                                     > np.array(per_seed[1.0]["walk_sure"]))),
        "crossfade_sure": judge.verdict(np.concatenate(fades), jm)["sure"],
        "even_jump": 1 / (WALK_K - 1),
    }
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "t4.json").write_text(json.dumps(t4, indent=1))
    if charts:
        from vae import plots
        plots.topic4(out, t4)
    return t4


SIZES = (2, 8, 32)
LL_K = 100


def topic5(out: Path = Path("docs"), seeds=range(5), charts: bool = True, k: int = LL_K) -> dict:
    """More numbers: VAEs with 2, 8 and 32 latent numbers (beta 1). Per size: the test
    log-likelihood estimated by importance sampling with k codes per picture, the ELBO split into
    rebuild and KL, how many axes carry information, and what the judge makes of N(0, I) dreams."""
    s = data.splits()
    Xte = s["test"][0]
    jm = judge.get()
    rows = {}
    for d in SIZES:
        v = {key: [] for key in ("nll", "elbo", "rec", "kl", "used", "sure", "spread", "params")}
        for seed in seeds:
            model, _ = train.get("vae", seed, latent=d)
            rec, kl = _elbo_parts(model, Xte, seed)
            ll = latent.log_likelihood(model, Xte, k, torch.Generator().manual_seed(seed + 4000))
            mu = latent.encode(model, Xte)
            dream = judge.verdict(latent.decode(
                model, np.random.default_rng(seed + 2000).standard_normal((N_DREAMS, d))), jm)
            for key, x in (("nll", -ll.mean()), ("elbo", rec + kl), ("rec", rec), ("kl", kl),
                           ("used", latent.used_axes(mu)),
                           ("sure", dream["sure"]), ("spread", dream["spread"]),
                           ("params", sum(p.numel() for p in model.parameters()))):
                v[key].append(x)
        rows[str(d)] = {key: _agg(x) for key, x in v.items()}
    first = train.get("vae", seeds[0], latent=SIZES[-1])[0]
    t5 = {"seeds": list(seeds), "sizes": list(SIZES), "k": k, "vae": rows,
          # share of the variance the 2-D map of the largest size keeps (first seed, as charted)
          "pca_share": latent.pca2(latent.encode(first, Xte))[1]}
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "t5.json").write_text(json.dumps(t5, indent=1))
    if charts:
        from vae import plots
        plots.topic5(out, t5)
    return t5


def topic6(out: Path = Path("docs"), seeds=range(5), charts: bool = True) -> dict:
    """Asking for a class: the conditional VAE decodes the same 1,000 N(0, I) codes once per class.
    Per class, the share the judge calls that class (hit) and calls it >= 90% sure (sure hit),
    beside the judge's accuracy on real pictures of the class (its ceiling) and the share of the
    plain VAE's dreams it calls that class (what you get without asking)."""
    s = data.splits()
    Xte, yte = s["test"]
    jm = judge.get()
    pred = judge.probs(Xte, jm).argmax(1)
    real_acc = [float((pred[yte == c] == c).mean()) for c in range(10)]
    per = {k: [] for k in ("hit", "sure_hit", "vae_share")}  # per seed: 10 values
    cv = {k: [] for k in ("elbo", "rec", "kl", "sure", "spread")}
    va = {k: [] for k in ("elbo", "rec", "kl")}
    for seed in seeds:
        cvae, _ = train.get("cvae", seed)
        vae, _ = train.get("vae", seed)
        Z = np.random.default_rng(seed + 2000).standard_normal((N_DREAMS, 2))  # = topic 1's
        Ps = [judge.probs(latent.decode(cvae, Z, c), jm) for c in range(10)]
        per["hit"].append([(P.argmax(1) == c).mean() for c, P in enumerate(Ps)])
        per["sure_hit"].append([((P.argmax(1) == c) & (P.max(1) >= 0.9)).mean()
                                for c, P in enumerate(Ps)])
        pv = judge.probs(latent.decode(vae, Z), jm).argmax(1)
        per["vae_share"].append([(pv == c).mean() for c in range(10)])
        pooled = judge.summary(np.concatenate(Ps))
        rec, kl = _elbo_parts(cvae, Xte, seed, yte)
        for k, x in (("elbo", rec + kl), ("rec", rec), ("kl", kl), ("sure", pooled["sure"]),
                     ("spread", pooled["spread"])):
            cv[k].append(x)
        rec, kl = _elbo_parts(vae, Xte, seed)
        for k, x in (("elbo", rec + kl), ("rec", rec), ("kl", kl)):
            va[k].append(x)
    t6 = {
        "seeds": list(seeds),
        "real_acc": real_acc,
        "per_class": {k: [_agg(col) for col in np.array(v).T] for k, v in per.items()},
        "overall": {k: _agg(np.array(v).mean(1)) for k, v in per.items()},
        "cvae": {k: _agg(x) for k, x in cv.items()},
        "vae": {k: _agg(x) for k, x in va.items()},
    }
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "t6.json").write_text(json.dumps(t6, indent=1))
    if charts:
        from vae import plots
        plots.topic6(out, t6)
    return t6
