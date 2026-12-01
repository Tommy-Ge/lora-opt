"""Exp 4: non-convex two-layer tanh network, adapting the hidden layer W1 in R^{32 x 32}.

The task is realizable (teacher = W0 + dense Delta), so f* = 0. The non-convex theory
controls min_t E||grad f(W_t)||^2, so both the loss and the squared gradient norm are shown.
L is unknown, so every method's stepsize is tuned on the same grid.
"""

import matplotlib.pyplot as plt

from lora_opt.problems import TeacherMLP
from lora_opt.runner import compare, dump, plot_gap, save, summarize

RANKS, STEPS, GRID = [2, 8], 20000, [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]

prob = TeacherMLP(d=32, h=32, o=8, N=500, seed=0)
fig, axes = plt.subplots(2, len(RANKS), figsize=(5.6 * len(RANKS), 7.6), sharex=True)
summary = dict(problem=prob.name, f_star=0.0, ranks={})
for j, r in enumerate(RANKS):
    res = compare(prob, r, STEPS, lr_grid=GRID, tune_all=True)
    plot_gap(axes[0, j], res, 0.0, floor=1e-14)
    plot_gap(axes[1, j], res, 0.0, floor=1e-20, key="gnorm2")
    axes[0, j].set_title(f"$r={r}$")
    summary["ranks"][r] = s = summarize(res, 0.0)
    for m, v in s.items():
        print(f"r={r} {m:30s} lr={v['lr']:.3g}  final loss {v['final_gap_median']:.3e} "
              f"|grad|^2 {v['final_gradnorm2_median']:.2e}")
axes[0, 0].set_ylabel(r"$f(W_t)$  ($f^\star = 0$)")
axes[1, 0].set_ylabel(r"$\|\nabla f(W_t)\|_F^2$")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.06))
fig.suptitle("Two-layer tanh network (non-convex, realizable)")
save(fig, "exp4_mlp")
dump(summary, "exp4_mlp")
