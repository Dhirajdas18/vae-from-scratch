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


def map_panels(Z: np.ndarray, y: np.ndarray, title: str, path: Path) -> None:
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
        ax.set_xlabel("z₁")
    for ax in axes[:, 0]:
        ax.set_ylabel("z₂")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="semibold", color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def picture_rows(rows: list[tuple[str, np.ndarray]], title: str, path: Path) -> None:
    """Each row: a label and pictures (n, 784) in [0, 1], drawn dark-on-light."""
    style()
    n = max(len(p) for _, p in rows)
    fig, axes = plt.subplots(len(rows), n, figsize=(n * 0.9 + 1.6, len(rows) * 1.05 + 0.6))
    for r, (label, pics) in enumerate(rows):
        for i, ax in enumerate(axes[r]):
            ax.set_axis_off()
            if i < len(pics):
                ax.imshow(1 - pics[i].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        axes[r, 0].text(-0.15, 0.5, label, transform=axes[r, 0].transAxes, ha="right",
                        va="center", fontsize=9, color=TEXT_2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="semibold", color=TEXT)
    fig.subplots_adjust(left=0.17, right=0.99, top=0.86, bottom=0.02, wspace=0.05, hspace=0.08)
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
