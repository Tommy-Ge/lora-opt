# lora-opt: does LoRA reach the full fine-tuning solution?

A small, exactly measurable reproduction of the core claims of

- **RAC-LoRA**: Malinovsky, Michieli, Hammoud, Ceritli, Elesedy, Ozay, Richtárik. *Randomized Asymmetric Chain of LoRA: The First Meaningful Theoretical Framework for Low-Rank Adaptation.* arXiv:2410.08305.
- **Bernoulli-LoRA**: Sokolov, Sadiev, Demidovich, Al-Qahtani, Richtárik. *Bernoulli-LoRA: A Theoretical Framework for Randomized Low-Rank Adaptation.* arXiv:2508.03820.

The experiments use problems where the full-parameter fine-tuning (FPFT) optimum `f*` is known exactly or to about 1e-12. Every curve therefore measures the actual distance to FPFT, not to another baseline. Everything runs on a laptop CPU in a few minutes with NumPy.

The derivation notes are in [`notes/rac_lora_notes.pdf`](notes/rac_lora_notes.pdf). They give a 4-page, step-by-step re-derivation of the GD convergence theorems (smooth non-convex and PL), with every inequality tagged by the assumption it uses, plus a section on where exactly the randomness is needed.

## Claims checked

| Paper claim | Verdict here | Evidence |
|---|---|---|
| Plain LoRA cannot reach the FPFT optimum when the optimal update has rank > r | ✅ It stalls **exactly** at the best rank-r value, matching the closed-form reduced-rank regression optimum to machine precision | Exp 1 |
| A chain without randomization can stall | ✅ With a fixed sketch, the iterates provably stay in an affine subspace, and every experiment shows the plateau | Exp 0, 1, 3, 4 |
| RAC-LoRA converges to the FPFT solution | ✅ It reaches `f*` up to float precision on linear and logistic regression, and drives the loss and ‖∇f‖² of a realizable non-convex MLP toward 0 (loss 4e-17 at r = 8) | Exp 0, 1, 3, 4 |
| The rate is governed by λ_min(E[H]) = r/n, so the cost grows linearly in n/r | ✅ For κ = 1 the measured per-step contraction is r/n ± 1.3%, and the bound holds for κ = 10 with a factor of about 2 to spare | Exp 2 |
| Bernoulli-LoRA's constant is p·r/m + (1−p)·r/n | ✅ With p = ½ it matches within ±4.5% for κ = 1; when m < n the left sketch makes it faster than RAC-LoRA | Exp 1, 2 |

Two things did **not** match the paper exactly, and I report them as observed:

1. **LoRA at γ = 1/L.** The paper says LoRA and COLA *may diverge* at γ = 1/L on its toy example. In my implementation (Gaussian A, B = 0, no α/r factor), LoRA did not diverge there. It does lose stability in another way: on one linear-regression instance (`tests/test_core.py`) it settles into a **period-2 oscillation** above the rank-r optimum, consistent with `(A, B) ↦ f(W0 + BA)` not being L-smooth. At 0.5/L the same instance converges to the rank-r optimum.
2. **Chain of LoRA with random re-initialization** (the original COLA, both factors trained) *also* converged to `f*` in my runs. It was only slower and noisier than RAC-LoRA. The difference the theory makes is that RAC-LoRA comes with a guarantee and COLA does not. The experiments do not show COLA failing, and on logistic regression with r = 1 it is even faster per gradient than RAC-LoRA. The non-randomized chain is what fails.

## Methods

All methods act on one matrix `W ∈ R^{m×n}` and spend one full gradient per step, so the curves are compared per gradient evaluation.

| Name in plots | What it does |
|---|---|
| FPFT | GD on W |
| LoRA | `W = W0 + BA`, both factors trained, B = 0, Gaussian A, never merged |
| Chain of LoRA (fixed init) | train (A, B) for 10 steps, merge, restart from **the same** (A0, 0) |
| Asym. chain (fixed A) | RAC-LoRA without the randomization: the same frozen A every block |
| Chain of LoRA (random init) | COLA: fresh random A every block, both factors trained for 10 steps |
| RAC-LoRA | fresh Haar-random A each block, train only B, merge (`W ← W − γ ∇f(W) H`) |
| Bernoulli-LoRA | each block: with probability ½ a right sketch (train B), otherwise a left sketch (train A) |

Stepsizes: methods with a theory stepsize (FPFT, RAC-LoRA, Bernoulli-LoRA, asym. chain) use γ = 1/L. LoRA and the two COLA variants are tuned on the grid {2, 1, 0.5, 0.25, 0.1}/L. In the MLP, where L is unknown, every method is tuned on the same grid. Randomized methods use 5 seeds (20 in Exp 2), and the plots show the median with a min–max band.

## Results

### Exp 0: the toy quadratic from the RAC-LoRA paper (`W ∈ R^{3×3}`, r = 1)

![toy](figures/exp0_toy.png)

### Exp 1: linear regression, where f\* and the best rank-r value are exact

`f(W) = ‖XWᵀ − Y‖²/2N`, `m = 20`, `n = 40`, κ = 10, and the target is `W0 + dense Δ`. The dotted red line is the exact optimum over `W0 + {rank ≤ r}` (reduced-rank regression). LoRA lands on it to all printed digits:

| r | best rank-r gap (closed form) | LoRA final gap |
|---|---|---|
| 1 | 31.640331370256387 | 31.640331370256387 |
| 4 | 19.08054034804383 | 19.08054034804383 |
| 8 | 9.822263728045257 | 9.822263728045257 |

![linreg](figures/exp1_linreg.png)

### Exp 2: the rate scales with r/n

Left: for κ = 1 the theory rate is exact (see Remark 1 in the notes), and the measured contraction lies on the line. Middle: for κ = 10 the theory is a lower bound on 1 − ρ, and the measured value is about 2.1–2.3× above it. Right: the number of steps to reach 1e-6 grows like `(n/r)·ln 10⁶`.

![rate](figures/exp2_rate.png)

### Exp 3: multinomial logistic regression (strongly convex, not quadratic)

`W ∈ R^{10×50}` (10 classes, 50 features), with L2 regularization λ = 0.01. `f*` comes from L-BFGS, with gradient norm 8e-10 at the solution. Final gap `f(W_T) − f*` after 20k gradient steps (median of 5 seeds):

| r | LoRA | COLA fixed init | Asym. chain fixed A | COLA random init | RAC-LoRA | Bernoulli-LoRA |
|---|---|---|---|---|---|---|
| 1 | 1.14 | 0.249 | 1.39 | 3.2e-10 | 3.2e-7 | ≤1e-13 |
| 4 | 0.546 | 0.204 | 1.31 | ≤1e-13 | ≤1e-13 | ≤1e-13 |

Here m = 10 < n = 50. The left sketch's constant is r/m = 5× the right sketch's r/n, which is why Bernoulli-LoRA is much faster than RAC-LoRA (right sketch). Per gradient, randomly re-initialized COLA beats RAC-LoRA on this problem. Training both factors uses more information per step, which the guarantee-oriented design gives up.

![logreg](figures/exp3_logreg.png)

### Exp 4: a non-convex two-layer tanh network

`f(W1) = ‖tanh(X W1ᵀ) W2ᵀ − Y‖²/2N`, with `W1 ∈ R^{32×32}` adapted and `W2` frozen. The labels come from a teacher `W0 + dense Δ`, so the problem is non-convex but `f* = 0` is attainable. The bottom row shows ‖∇f‖², the quantity the non-convex theorem controls. With m = n, RAC-LoRA and Bernoulli-LoRA have the same constant, and their curves coincide.

| r | LoRA | COLA fixed init | Asym. chain fixed A | COLA random init | RAC-LoRA | Bernoulli-LoRA |
|---|---|---|---|---|---|---|
| 2 (final loss) | 0.599 | 0.403 | 1.05 | 2.1e-5 | 1.6e-7 | 1.6e-7 |
| 8 (final loss) | 0.144 | 0.265 | 0.755 | 2.4e-10 | 4e-17 | 4e-17 |

![mlp](figures/exp4_mlp.png)

## Reproduce

```bash
uv sync
uv run python experiments/exp0_toy.py      # seconds
uv run python experiments/exp1_linreg.py   # seconds
uv run python experiments/exp2_rate.py     # ~8 min (add --plot-only to redraw from results/)
uv run python experiments/exp3_logreg.py   # ~10 min
uv run python experiments/exp4_mlp.py      # ~10 min
uv run pytest -q                           # gradient checks, E[H] = (r/n) I, LoRA = best rank-r, exact (1 - r/n)^t rate
cd notes && pdflatex rac_lora_notes.tex
```

## Layout

```
src/lora_opt/problems.py   linear / logistic regression, teacher MLP, toy quadratic (with f*, best rank-r)
src/lora_opt/methods.py    FPFT, LoRA, generic chain (left/right/Bernoulli sketch, fixed/random, one/both factors)
src/lora_opt/runner.py     seeds, stepsize tuning, plotting
experiments/               one script per experiment -> figures/*.png|pdf, results/*.json
notes/                     LaTeX derivation notes
tests/                     unit tests
```

## Scope and limits

- There is one adapted matrix per problem. A real network has many matrices plus nonlinear coupling between them. The MLP experiment is the only non-convex case.
- Everything uses full-batch GD. The papers also analyse SGD, random reshuffling and federated variants, and none of those are reproduced here.
- Sketches are Haar-orthonormal. Their row space has the same distribution as that of a Gaussian sketch, so the projection `H` is identical to the one in the paper, and plain GD on the trainable factor equals the paper's pseudo-inverse step.
