"""Exp 0: the 3 x 3 quadratic from Figure 1 of the RAC-LoRA paper (rank r = 1).

Every method is run at the stepsize 1/L used by the theory and at a smaller one.
"""

import matplotlib.pyplot as plt

from lora_opt.problems import ToyQuadratic
from lora_opt.runner import STYLE, band, dump, run, save

prob, R, STEPS = ToyQuadratic(), 1, 1500
METHODS = ["FPFT", "LoRA", "Chain of LoRA (fixed init)", "Asym. chain (fixed A)",
           "Chain of LoRA (random init)", "RAC-LoRA", "Bernoulli-LoRA"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
summary = {}
for ax, c in zip(axes, (1.0, 0.2), strict=True):
    lr = c / prob.L
    for m in METHODS:
        loss, _ = run(prob, m, R, STEPS, lr, seeds=range(10))
        gap = loss - prob.f_star
        band(ax, gap.clip(1e-13), m, **STYLE[m])
        summary[f"{m} @ {c:g}/L"] = dict(
            final_gap_median=float(sorted(gap[:, -1])[len(gap) // 2]),
            diverged_runs=int((~(gap[:, -1] < 1e12)).sum()))
        print(f"lr={c:g}/L  {m:30s} final gap {summary[f'{m} @ {c:g}/L']}")
    ax.set_yscale("log")
    ax.set_ylim(1e-13, 1e3)
    ax.set_title(f"stepsize $\\gamma = {c:g}/L$")
    ax.set_xlabel("gradient evaluations")
    ax.grid(alpha=0.3, which="both", lw=0.4)
axes[0].set_ylabel(r"$f(W_t) - f^\star$")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.12))
fig.suptitle(r"Toy quadratic from the RAC-LoRA paper: $W\in\mathbb{R}^{3\times 3}$, $r=1$, "
             r"$M=\mathrm{diag}(10,1,\dots,1)$", y=1.03)
save(fig, "exp0_toy")
dump(summary, "exp0_toy")
