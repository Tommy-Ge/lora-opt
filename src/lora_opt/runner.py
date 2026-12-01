"""Running methods over seeds, stepsize tuning, and plotting helpers."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .methods import METHODS  # noqa: E402
from .problems import Problem  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG, RES = ROOT / "figures", ROOT / "results"

STYLE = {
    "FPFT": dict(color="black", ls="-", lw=2.0),
    "LoRA": dict(color="#d62728", ls="-"),
    "Chain of LoRA (fixed init)": dict(color="#ff7f0e", ls="--"),
    "Asym. chain (fixed A)": dict(color="#8c564b", ls=":"),
    "Chain of LoRA (random init)": dict(color="#9467bd", ls="-."),
    "RAC-LoRA": dict(color="#1f77b4", ls="-", lw=2.0),
    "Bernoulli-LoRA": dict(color="#2ca02c", ls="-", lw=2.0),
}
# methods whose analysis prescribes gamma = 1/L; the others are tuned on a grid
THEORY_LR = {"FPFT", "RAC-LoRA", "Bernoulli-LoRA", "Asym. chain (fixed A)"}


def run(prob: Problem, method: str, r: int, steps: int, lr: float, seeds=range(5), **kw):
    hs = [METHODS[method](prob, r=r, steps=steps, lr=lr, seed=s, **kw) for s in seeds]
    return np.stack([h.loss for h in hs]), np.stack([h.gnorm2 for h in hs])


def tune_lr(prob, method, r, steps, grid, **kw) -> float:
    """Stepsize from `grid` with the lowest final loss (seed 0); diverged runs lose."""
    best, best_lr = np.inf, grid[0]
    for lr in grid:
        loss, _ = run(prob, method, r, steps, lr, seeds=[0], **kw)
        last = loss[0, -1]
        if np.isfinite(last) and last < best:
            best, best_lr = last, lr
    return best_lr


def compare(prob: Problem, r: int, steps: int, methods=None, seeds=range(5), lr_grid=None,
            tune_all=False):
    """Run every method; returns {method: dict(lr, loss[seeds, T], gnorm2[seeds, T])}."""
    methods = methods or list(METHODS)
    base = 1.0 / prob.L if np.isfinite(prob.L) else None
    out = {}
    for m in methods:
        if not tune_all and m in THEORY_LR and base is not None:
            lr = base
        else:
            grid = lr_grid if lr_grid is not None else [c * base for c in (2, 1, 0.5, 0.25, 0.1)]
            lr = tune_lr(prob, m, r, steps, grid)
        loss, g = run(prob, m, r, steps, lr, seeds=seeds)
        out[m] = dict(lr=lr, loss=loss, gnorm2=g)
    return out


def band(ax, y, label, **style):
    """Median over seeds with a min-max band."""
    y = np.where(np.isfinite(y), y, np.nan)
    t = np.unique(np.linspace(0, y.shape[1] - 1, 2000).astype(int))  # keep vector PDFs small
    y = y[:, t]
    med = np.nanmedian(y, axis=0)
    ax.plot(t, med, label=label, **style)
    if y.shape[0] > 1:
        ax.fill_between(t, np.nanmin(y, axis=0), np.nanmax(y, axis=0),
                        color=style.get("color"), alpha=0.15, lw=0)


def plot_gap(ax, res, f_star, floor=1e-15, key="loss"):
    for m, d in res.items():
        y = d[key] - (f_star if key == "loss" else 0.0)
        band(ax, np.maximum(y, floor), m, **STYLE[m])
    ax.set_yscale("log")
    ax.set_xlabel("gradient evaluations")
    ax.grid(alpha=0.3, which="both", lw=0.4)


def summarize(res, f_star) -> dict:
    return {
        m: dict(
            lr=float(d["lr"]),
            final_gap_median=float(np.median(d["loss"][:, -1] - f_star)),
            final_gap_max=float(np.max(d["loss"][:, -1] - f_star)),
            final_gradnorm2_median=float(np.median(d["gnorm2"][:, -1])),
        )
        for m, d in res.items()
    }


def save(fig, name: str):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=160, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def dump(obj, name: str):
    RES.mkdir(exist_ok=True)
    (RES / f"{name}.json").write_text(json.dumps(obj, indent=2))
