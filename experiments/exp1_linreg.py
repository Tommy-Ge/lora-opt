"""Exp 1: multi-output linear regression, where both f* and the best rank-r value are exact.

Claim checked: plain LoRA stalls at the best rank-r value (reduced-rank regression /
Eckart-Young), while RAC-LoRA and Bernoulli-LoRA converge to the FPFT optimum.
"""

import matplotlib.pyplot as plt

from lora_opt.problems import LinearRegression
from lora_opt.runner import compare, dump, plot_gap, save, summarize

RANKS, STEPS = [1, 4, 8], 3000

prob = LinearRegression(m=20, n=40, N=400, kappa=10.0, seed=0)
fig, axes = plt.subplots(1, len(RANKS), figsize=(5.2 * len(RANKS), 4.2), sharey=True)
summary = dict(problem=prob.name, f_star=prob.f_star, L=prob.L, mu=prob.mu, ranks={})
for ax, r in zip(axes, RANKS, strict=True):
    res = compare(prob, r, STEPS)
    fr, _ = prob.best_rank_r(r)
    ax.axhline(fr - prob.f_star, color="#d62728", lw=0.8, ls=(0, (1, 2)),
               label="best rank-$r$ update (exact)")
    plot_gap(ax, res, prob.f_star)
    ax.set_title(f"$r={r}$  ($m={prob.shape[0]}, n={prob.shape[1]}$, $\\kappa=10$)")
    s = summarize(res, prob.f_star)
    s["best_rank_r_gap"] = fr - prob.f_star
    summary["ranks"][r] = s
    print(f"r={r}: best rank-r gap {fr - prob.f_star:.6e}")
    for m, v in s.items():
        if isinstance(v, dict):
            print(f"   {m:30s} lr={v['lr']:.3g}  final gap {v['final_gap_median']:.3e}")
axes[0].set_ylabel(r"$f(W_t) - f^\star$")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.12))
fig.suptitle("Linear regression: only randomized chains reach the full fine-tuning optimum")
save(fig, "exp1_linreg")
dump(summary, "exp1_linreg")
