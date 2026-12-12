"""README charts: shared style (same as the series' other repos), the latent map as small
multiples (10 classes > 8 fixed colours, so one class per panel over the rest in grey), and grids of
pictures.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e6e5e1"
# Categorical slots in fixed order (validated: CVD + normal-vision separation pass).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MUTED = "#a3a29c"


def style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 13,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "lines.linewidth": 2,
            "legend.frameon": False,
            "legend.labelcolor": TEXT_2,
            "font.size": 10,
            "figure.dpi": 110,
        }
    )

from vae.data import CLASSES  # noqa: E402

ACCENT = SERIES[0]


def map_panels(Z: np.ndarray, y: np.ndarray, title: str, path: Path,
               axis: tuple[str, str] = ("z₁", "z₂")) -> None:
    """One panel per class: that class in the accent colour, every other code in light grey."""
    style()
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.8), sharex=True, sharey=True)
    lo, hi = np.percentile(Z, [0.5, 99.5], axis=0)
    pad = 0.05 * (hi - lo)
    for c, ax in enumerate(axes.flat):
        ax.scatter(*Z[y != c].T, s=2, color=GRID, linewidths=0, rasterized=True)
        ax.scatter(*Z[y == c].T, s=3, color=ACCENT, linewidths=0, alpha=0.6, rasterized=True)
        ax.set_title(CLASSES[c], fontsize=10, color=TEXT)
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        ax.tick_params(labelsize=8)
    for ax in axes[1]:
        ax.set_xlabel(axis[0])
    for ax in axes[:, 0]:
        ax.set_ylabel(axis[1])
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="semibold", color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def picture_rows(rows: list[tuple[str, np.ndarray]], title: str, path: Path) -> None:
    """Each row: a label and pictures (n, 784) in [0, 1], drawn dark-on-light."""
    style()
    n = max(len(p) for _, p in rows)
    height = len(rows) * 1.05 + 0.6
    fig, axes = plt.subplots(len(rows), n, figsize=(n * 0.9 + 1.6, height))
    for r, (label, pics) in enumerate(rows):
        for i, ax in enumerate(axes[r]):
            ax.set_axis_off()
            if i < len(pics):
                ax.imshow(1 - pics[i].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        axes[r, 0].text(-0.15, 0.5, label, transform=axes[r, 0].transAxes, ha="right",
                        va="center", fontsize=9, color=TEXT_2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="semibold", color=TEXT)
    fig.subplots_adjust(left=0.17, right=0.99, top=1 - 0.6 / height, bottom=0.02, wspace=0.05,
                        hspace=0.08)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def topic1(out: Path, seed: int) -> None:
    from vae import data, latent, train

    s = data.splits()
    model, _ = train.get("ae", seed)
    Xte, yte = s["test"]
    Zte = latent.encode(model, Xte)
    map_panels(Zte, yte, "Where the 10,000 test pictures land in 2 numbers (plain autoencoder)",
               out / "t1_map.png")
    first = np.array([np.flatnonzero(yte == c)[0] for c in range(10)])  # one per class
    mean, cov = latent.fit(latent.encode(model, s["train"][0]))
    rng = np.random.default_rng(seed + 3000)  # display only; numbers use seed + 2000
    fitted = latent.sample(12, mean, cov, rng)
    rows = [("real", Xte[first]),
            ("rebuilt", latent.decode(model, Zte[first])),
            ("random\nN(0, I)", latent.decode(model, rng.standard_normal((12, 2)))),
            ("random, fitted\nto its codes", latent.decode(model, fitted))]
    picture_rows(rows, "Real, rebuilt, and decoded from random points (plain autoencoder)",
                 out / "t1_dreams.png")


def topic2(out: Path, t2: dict) -> None:
    from vae import data, latent, train

    style()
    c = t2["curve"]
    ep = np.arange(1, len(c["val"]) + 1)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(ep, c["train"], color=SERIES[0], label="training")
    ax.plot(ep, c["val"], color=SERIES[1], label="validation")
    ax.axvline(15, color=MUTED, linewidth=1, linestyle="--")
    ax.annotate(f"15 epochs (used): {c['val_at_15']:.1f}", (15, c["val_at_15"]),
                xytext=(6, 14), textcoords="offset points", color=TEXT_2, fontsize=9)
    ax.annotate(f"best, epoch {c['best_epoch']}: {c['best_val']:.1f}",
                (c["best_epoch"], c["best_val"]), xytext=(-110, -22),
                textcoords="offset points", color=TEXT_2, fontsize=9)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss = rebuild + KL (nats per picture)")
    ax.set_title(f"VAE loss per epoch, seed {c['seed']}, run on to 30 epochs")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "t2_curve.png", dpi=110)
    plt.close(fig)

    seed = t2["seeds"][0]
    Xte, yte = data.splits()["test"]
    first = np.array([np.flatnonzero(yte == k)[0] for k in range(10)])  # one per class
    ae, _ = train.get("ae", seed)
    vae, _ = train.get("vae", seed)
    rows = [("real", Xte[first]),
            ("autoencoder", latent.decode(ae, latent.encode(ae, Xte[first]))),
            ("VAE (from μ)", latent.decode(vae, latent.encode(vae, Xte[first])))]
    picture_rows(rows, "Real and rebuilt test pictures, one per class", out / "t2_rebuild.png")


def grids(panels: list[tuple[str, np.ndarray]], G: np.ndarray, title: str, path: Path,
          cols: int | None = None) -> None:
    """12x12 mosaics of decodes (144, 784) in grid order, cols per row (default: all in one row),
    axes labelled with the z value at each cell's centre."""
    style()
    n = int(round(len(G) ** 0.5))
    q = G[:n, 0]
    cols = cols or len(panels)
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 6.6 * rows))
    for ax, (label, pics) in zip(np.ravel(axes), panels, strict=True):
        mosaic = (1 - pics.reshape(n, n, 28, 28)).transpose(0, 2, 1, 3).reshape(n * 28, n * 28)
        ax.imshow(mosaic, cmap="gray", vmin=0, vmax=1)
        ticks = np.arange(n) * 28 + 13.5
        ax.set_xticks(ticks[::2], [f"{v:.1f}" for v in q[::2]])
        ax.set_yticks(ticks[::2], [f"{v:.1f}" for v in q[::-1][::2]])
        ax.set_xlabel("z₁")
        ax.set_ylabel("z₂")
        ax.grid(False)
        ax.set_title(label, fontsize=11)
        ax.tick_params(labelsize=8, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="semibold", color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def topic3(out: Path, seed: int) -> None:
    from vae import data, latent, train

    s = data.splits()
    Xtr = s["train"][0]
    Xte, yte = s["test"]
    vae, _ = train.get("vae", seed)
    ae, _ = train.get("ae", seed)
    G = latent.grid()
    grids([("VAE", latent.decode(vae, G)), ("plain autoencoder", latent.decode(ae, G))], G,
          "The same 144 points, decoded by each network (12 × 12 grid at bell-curve quantiles)",
          out / "t3_grids.png")
    map_panels(latent.encode(vae, Xte), yte,
               "Where the 10,000 test pictures land in 2 numbers (VAE, at μ)", out / "t3_map.png")
    dreams = latent.decode(vae, np.random.default_rng(seed + 2000).standard_normal((12, 2)))
    idx, _ = latent.nearest(dreams, Xtr)
    picture_rows([("VAE dream\nN(0, I)", dreams), ("nearest\ntraining picture", Xtr[idx])],
                 "Random dreams and the closest picture the network was trained on",
                 out / "t3_copies.png")


def topic4(out: Path, t4: dict) -> None:
    from vae import data, latent, report, train

    style()
    seed = t4["seeds"][0]
    betas = t4["betas"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    panels = [("rec", "rebuild (nats per picture)", 1), ("kl", "KL (nats per picture)", 1),
              ("sure", "N(0, I) dreams judged ≥ 90% sure", 100),
              ("walk_jump", "biggest jump in a walk (share)", 1)]
    for ax, (key, label, scale) in zip(axes, panels, strict=True):
        m = np.array([t4["vae"][str(b)][key]["mean"] for b in betas]) * scale
        lo = np.array([t4["vae"][str(b)][key]["min"] for b in betas]) * scale
        hi = np.array([t4["vae"][str(b)][key]["max"] for b in betas]) * scale
        ax.errorbar(betas, m, yerr=[m - lo, hi - m], color=ACCENT, marker="o", capsize=3)
        ax.set_xscale("log", base=2)
        ax.set_xticks(betas, [f"{b:g}" for b in betas])
        ax.minorticks_off()
        ax.set_xlabel("β")
        ax.set_title(label, fontsize=10)
    axes[3].axhline(t4["even_jump"], color=MUTED, linewidth=1, linestyle="--")
    axes[3].annotate("even change", (betas[0], t4["even_jump"]), xytext=(0, 5),
                     textcoords="offset points", color=TEXT_2, fontsize=8)
    fig.suptitle("What the β knob trades (5 networks each: mean, bars = min–max)", x=0.01,
                 ha="left", fontsize=13, fontweight="semibold", color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "t4_beta.png", dpi=110)
    plt.close(fig)

    Xte, yte = data.splits()["test"]
    X10 = Xte[report.first_per_class(yte)]
    ae, _ = train.get("ae", seed)
    vae, _ = train.get("vae", seed)
    t = np.linspace(0, 1, 12)[:, None]
    rows = []
    for a, b in report.CHART_PAIRS:
        name = f"{data.CLASSES[a]} → {data.CLASSES[b]}"
        for label, m in (("autoencoder", ae), ("VAE", vae)):
            Z = latent.encode(m, X10[[a, b]])
            rows.append((f"{name}\n{label}", latent.decode(m, latent.walk(Z[0], Z[1], 12))))
        rows.append(("pixel cross-fade", (1 - t) * X10[a] + t * X10[b]))
    picture_rows(rows, "Walking in a straight line between two real test pictures (seed 0)",
                 out / "t4_walks.png")

    G = latent.grid()
    grids([(f"β = {b:g}", latent.decode(train.get("vae", seed, beta=b)[0], G)) for b in betas],
          G, "The same 144 points, decoded by VAEs trained with each β (seed 0)",
          out / "t4_grids.png", cols=2)


def topic5(out: Path, t5: dict) -> None:
    from vae import data, latent, report, train

    style()
    sizes = t5["sizes"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    panels = [("nll", "−log p(x), importance-sampled", 1), ("rec", "rebuild (nats per picture)", 1),
              ("kl", "KL (nats per picture)", 1), ("sure", "N(0, I) dreams judged ≥ 90% sure", 100)]
    for ax, (key, label, scale) in zip(axes, panels, strict=True):
        m = np.array([t5["vae"][str(d)][key]["mean"] for d in sizes]) * scale
        lo = np.array([t5["vae"][str(d)][key]["min"] for d in sizes]) * scale
        hi = np.array([t5["vae"][str(d)][key]["max"] for d in sizes]) * scale
        ax.errorbar(sizes, m, yerr=[m - lo, hi - m], color=ACCENT, marker="o", capsize=3)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sizes, [str(d) for d in sizes])
        ax.minorticks_off()
        ax.set_xlabel("latent numbers")
        ax.set_title(label, fontsize=10)
    fig.suptitle("2, 8 or 32 latent numbers (5 VAEs each: mean, bars = min–max; lower loss is "
                 "better)", x=0.01, ha="left", fontsize=13, fontweight="semibold", color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "t5_sizes.png", dpi=110)
    plt.close(fig)

    seed = t5["seeds"][0]
    Xte, yte = data.splits()["test"]
    first = report.first_per_class(yte)
    nets = {d: train.get("vae", seed, latent=d)[0] for d in sizes}
    rows = [("real", Xte[first])]
    rows += [(f"rebuilt,\n{d} numbers", latent.decode(m, latent.encode(m, Xte[first])))
             for d, m in nets.items()]
    rng = np.random.default_rng(seed + 3000)  # display only; numbers use seed + 2000
    rows += [(f"dreamed,\n{d} numbers", latent.decode(m, rng.standard_normal((10, d))))
             for d, m in nets.items()]
    picture_rows(rows, "Rebuilt and dreamed clothes with 2, 8 and 32 latent numbers (seed 0)",
                 out / "t5_pictures.png")
    P, share = latent.pca2(latent.encode(nets[32], Xte))
    map_panels(P, yte, f"32 latent numbers, flattened to 2 by PCA, seed {seed} (keeps "
               f"{share:.0%} of the variance)", out / "t5_map32.png",
               axis=("PCA direction 1", "PCA direction 2"))


def topic6(out: Path, t6: dict) -> None:
    from vae import latent, train

    style()
    seed = t6["seeds"][0]
    cvae, _ = train.get("cvae", seed)
    Z = np.random.default_rng(seed + 3000).standard_normal((12, 2))  # display only
    picture_rows([(CLASSES[c], latent.decode(cvae, Z, c)) for c in range(10)],
                 "Asking for each class: the same 12 random codes in every row (seed 0)",
                 out / "t6_classes.png")

    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    y = np.arange(10)
    real = np.array(t6["real_acc"]) * 100
    hit = t6["per_class"]["hit"]
    m = np.array([h["mean"] for h in hit]) * 100
    lo = np.array([h["min"] for h in hit]) * 100
    hi = np.array([h["max"] for h in hit]) * 100
    ax.barh(y + 0.2, real, height=0.38, color=MUTED, label="real test pictures: judge correct")
    ax.barh(y - 0.2, m, height=0.38, color=ACCENT, xerr=[m - lo, hi - m],
            error_kw={"ecolor": TEXT_2, "capsize": 2, "elinewidth": 1},
            label="asked the conditional VAE: judge agrees")
    ax.axvline(10, color=TEXT_2, linewidth=1, linestyle="--")
    ax.annotate("chance", (10, 9.6), xytext=(4, 0), textcoords="offset points", color=TEXT_2,
                fontsize=8)
    ax.set_yticks(y, CLASSES)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of pictures the judge calls the asked-for class")
    ax.grid(axis="y", visible=False)
    ax.set_title("Asked for a class, got that class? (5 networks: mean, bars = min–max)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.tight_layout()
    fig.savefig(out / "t6_hits.png", dpi=110)
    plt.close(fig)
