"""Exp 2: the convergence rate of RAC-LoRA scales with r/n (lambda_min(E[H]) = r/n).

With a right sketch, gamma = 1/L and a quadratic with Sigma = X^T X / N, one step is
    W_{t+1} - W* = (W_t - W*) (I - gamma Sigma H_t)   (for Sigma = I: (W_t - W*)(I - H_t)).
For kappa = 1 this gives E[f(W_t) - f*] = (1 - r/n)^t (f(W_0) - f*) *exactly*; for
kappa > 1 the theory only gives the upper bound (1 - mu r / (L n))^t.
Bernoulli-LoRA's analogue is lambda_min = p r/n + (1-p) r/m.
"""

import json
import sys

import matplotlib.pyplot as plt
import numpy as np

from lora_opt.problems import LinearRegression
from lora_opt.runner import RES, STYLE, dump, run, save

M, SEEDS = 20, range(20)
NS, RS = [20, 40, 80, 160], [1, 2, 4, 8]


def fitted_rate(loss, f_star, tol=1e-11):
    """Per-step contraction of the seed-averaged gap, fit on the part above tol*gap0."""
    gap = np.mean(loss - f_star, axis=0)
    keep = gap > tol * gap[0]
    t = np.arange(len(gap))[keep]
    slope = np.polyfit(t, np.log(gap[keep]), 1)[0]
    return 1.0 - np.exp(slope)  # = 1 - rho


rows = []
PLOT_ONLY = "--plot-only" in sys.argv  # reuse results/exp2_rate.json (the sweep takes ~8 min)
if PLOT_ONLY:
    rows = json.loads((RES / "exp2_rate.json").read_text())
for kappa in () if PLOT_ONLY else (1.0, 10.0):
    for n in NS:
        prob = LinearRegression(m=M, n=n, N=4 * n + 40, kappa=kappa, seed=1)
        for r in RS:
            if r > M:
                continue
            steps = int(min(40000, 30 * kappa * n / r)) + 10
            for method in ("RAC-LoRA", "Bernoulli-LoRA"):
                loss, _ = run(prob, method, r, steps, 1.0 / prob.L, seeds=SEEDS)
                lam = r / n if method == "RAC-LoRA" else 0.5 * r / n + 0.5 * r / M
                rows.append(dict(kappa=kappa, n=n, r=r, method=method, lam=lam,
                                 theory=lam / kappa, measured=fitted_rate(loss, prob.f_star)))
                print(f"kappa={kappa:g} n={n:4d} r={r} {method:15s} lam={lam:.4f} "
                      f"1-rho measured={rows[-1]['measured']:.5f}  bound={lam / kappa:.5f}")
if not PLOT_ONLY:
    dump(rows, "exp2_rate")

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
for ax, kappa in zip(axes[:2], (1.0, 10.0), strict=True):
    for method, mk in (("RAC-LoRA", "o"), ("Bernoulli-LoRA", "s")):
        R = [x for x in rows if x["kappa"] == kappa and x["method"] == method]
        ax.scatter([x["lam"] for x in R], [x["measured"] for x in R], marker=mk,
                   color=STYLE[method]["color"], label=method, zorder=3)
    lam = np.geomspace(4e-3, 1.0, 50)
    kind = " (exact)" if kappa == 1 else " (lower bound)"
    ax.plot(lam, lam / kappa, "k--", lw=1,
            label=r"theory $1-\rho = \lambda_{\min}\,\mu/L$" + kind)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\lambda_{\min}(\mathbb{E}[H])$   ($=r/n$ for RAC-LoRA)")
    ax.set_ylabel(r"measured $1-\rho$  (per-step contraction)")
    ax.set_title(f"$\\kappa = L/\\mu = {kappa:g}$  ($m={M}$, $n$ = 20..160, $r$ = 1..8)")
    ax.grid(alpha=0.3, which="both", lw=0.4)
    ax.legend(fontsize=8)

# iterations to reach 1e-6 relative gap vs n/r (kappa = 1)
ax = axes[2]
for n in NS:
    prob = LinearRegression(m=M, n=n, N=4 * n + 40, kappa=1.0, seed=1)
    xs, ys = [], []
    for r in RS:
        loss, _ = run(prob, "RAC-LoRA", r, int(40 * n / r) + 10, 1.0, seeds=SEEDS)
        gap = np.mean(loss - prob.f_star, axis=0)
        xs.append(n / r)
        ys.append(int(np.argmax(gap < 1e-6 * gap[0])))
    ax.plot(xs, ys, "o-", label=f"$n={n}$")
x = np.geomspace(2, 200, 20)
ax.plot(x, np.log(1e6) * x, "k--", lw=1, label=r"$(n/r)\,\ln 10^6$")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("$n / r$")
ax.set_ylabel(r"gradient steps to $10^{-6}$ relative gap")
ax.set_title(r"RAC-LoRA, $\kappa=1$: cost grows linearly in $n/r$")
ax.grid(alpha=0.3, which="both", lw=0.4)
ax.legend(fontsize=8)
save(fig, "exp2_rate")
