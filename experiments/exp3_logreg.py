"""Exp 3: L2-regularized multinomial logistic regression (strongly convex, not quadratic).

W in R^{K x d} with K = 10 classes and d = 50 features; f* from L-BFGS (grad norm ~1e-9).
"""

import matplotlib.pyplot as plt

from lora_opt.problems import LogisticRegression
from lora_opt.runner import compare, dump, plot_gap, save, summarize

RANKS, STEPS = [1, 4], 20000

prob = LogisticRegression(K=10, d=50, N=2000, lam=1e-2, seed=0)
print(prob.name, "L", prob.L, "mu", prob.mu, "f*", prob.f_star, prob.info)
fig, axes = plt.subplots(1, len(RANKS), figsize=(5.6 * len(RANKS), 4.2), sharey=True)
summary = dict(problem=prob.name, f_star=prob.f_star, L=prob.L, mu=prob.mu, ranks={})
for ax, r in zip(axes, RANKS, strict=True):
    res = compare(prob, r, STEPS)
    plot_gap(ax, res, prob.f_star, floor=1e-13)
    ax.set_title(f"$r={r}$  ($W\\in\\mathbb{{R}}^{{10\\times 50}}$, $\\lambda=10^{{-2}}$)")
    summary["ranks"][r] = s = summarize(res, prob.f_star)
    for m, v in s.items():
        print(f"r={r} {m:30s} lr={v['lr']:.3g}  final gap {v['final_gap_median']:.3e}")
axes[0].set_ylabel(r"$f(W_t) - f^\star$")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.12))
fig.suptitle("Logistic regression")
save(fig, "exp3_logreg")
dump(summary, "exp3_logreg")
