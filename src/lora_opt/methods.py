"""Full fine-tuning, LoRA and chained / randomized LoRA variants on one weight matrix.

All methods only touch the problem through f(W) and grad(W) = G, using
    d/dB f(W + B A) = G A^T,     d/dA f(W + B A) = B^T G.
Every method spends exactly one full gradient per step, so curves are compared per
gradient evaluation. The LoRA scaling alpha/r is folded into the stepsize.

Sketches. The frozen factor of an asymmetric LoRA block is drawn with orthonormal
rows (A, r x n) or orthonormal columns (B, m x r) from the Haar distribution, i.e.
the QR factor of a Gaussian matrix. Its row / column space has the same distribution as
that of a Gaussian sketch, so the projection
    H_A = A^T (A A^T)^+ A = A^T A,      H_B = B (B^T B)^+ B^T = B B^T
is the one in the RAC-LoRA analysis and E[H_A] = (r/n) I_n, E[H_B] = (r/m) I_m.
With orthonormal sketches plain GD on the trainable factor already equals the
pseudo-inverse-preconditioned step, so no extra preconditioning is needed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .problems import Problem


@dataclass
class History:
    method: str
    loss: list[float] = field(default_factory=list)
    gnorm2: list[float] = field(default_factory=list)  # ||grad f(W_t)||_F^2 of the merged W
    W: np.ndarray | None = None
    diverged: bool = False

    def log(self, f: float, G: np.ndarray) -> bool:
        self.loss.append(f)
        self.gnorm2.append(float(np.sum(G * G)))
        if not np.isfinite(f) or f > 1e12:
            self.diverged = True
        return self.diverged

    def finish(self, steps: int):
        """Pad a diverged run with +inf so every history has the same length."""
        pad = steps - len(self.loss)
        self.loss += [np.inf] * pad
        self.gnorm2 += [np.inf] * pad
        self.loss = np.asarray(self.loss)
        self.gnorm2 = np.asarray(self.gnorm2)
        return self


def haar_rows(rng, r: int, n: int) -> np.ndarray:
    """r x n matrix with orthonormal rows, row space uniform on the Grassmannian."""
    Q, R = np.linalg.qr(rng.standard_normal((n, r)))
    return (Q * np.sign(np.diag(R))).T


def haar_cols(rng, m: int, r: int) -> np.ndarray:
    return haar_rows(rng, r, m).T


# --------------------------------------------------------------------------- #
def fpft(prob: Problem, steps: int, lr: float, **_) -> History:
    """Full-parameter fine-tuning by gradient descent."""
    h, W = History("FPFT"), prob.W0.copy()
    for _ in range(steps):
        G = prob.grad(W)
        if h.log(prob.f(W), G):
            break
        W = W - lr * G
    h.W = W
    return h.finish(steps)


def lora(prob: Problem, r: int, steps: int, lr: float, seed: int = 0, **_) -> History:
    """Standard LoRA: W = W0 + B A, both factors trained, B = 0 and random A at init.

    A uses the usual Gaussian init scaled to unit-norm rows; it is never merged, so the
    reachable set is W0 + {rank <= r}.
    """
    rng = np.random.default_rng(seed)
    m, n = prob.shape
    A = rng.standard_normal((r, n)) / np.sqrt(n)
    B = np.zeros((m, r))
    h = History("LoRA")
    for _ in range(steps):
        W = prob.W0 + B @ A
        G = prob.grad(W)
        if h.log(prob.f(W), G):
            break
        B, A = B - lr * G @ A.T, A - lr * B.T @ G
    h.W = prob.W0 + B @ A
    return h.finish(steps)


def chain(
    prob: Problem,
    r: int,
    steps: int,
    lr: float,
    seed: int = 0,
    *,
    sketch: str = "right",
    p: float = 0.5,
    inner: int = 1,
    train: str = "one",
    resample: bool = True,
    name: str | None = None,
) -> History:
    """Chain of LoRA blocks: train a block for `inner` steps, merge it into W, restart.

    sketch   'right' : A (r x n) frozen, train B    -> W <- W - lr * G H_A
             'left'  : B (m x r) frozen, train A    -> W <- W - lr * H_B G
             'bernoulli' : each block picks 'right' with prob p, else 'left'
    train    'one'  : asymmetric (RAC-LoRA / Bernoulli-LoRA)
             'both' : both factors trained from (A_sampled, 0)  (Chain of LoRA / COLA);
                      only meaningful with sketch='right'
    resample True : a fresh random sketch each block (RAC-LoRA, randomized COLA)
             False: the same sketch every block (non-randomized chain)
    """
    rng = np.random.default_rng(seed)
    m, n = prob.shape
    h = History(name or f"chain({sketch},{train},{'rand' if resample else 'fixed'})")
    W = prob.W0.copy()
    fixed = {"right": haar_rows(rng, r, n), "left": haar_cols(rng, m, r)}
    t = 0
    while t < steps:
        side = sketch
        if sketch == "bernoulli":
            side = "right" if rng.random() < p else "left"
        if resample:
            S = haar_rows(rng, r, n) if side == "right" else haar_cols(rng, m, r)
        else:
            S = fixed[side]
        if side == "right":
            A, B = S, np.zeros((m, r))
        else:
            A, B = np.zeros((r, n)), S
        for _ in range(min(inner, steps - t)):
            Wc = W + B @ A
            G = prob.grad(Wc)
            if h.log(prob.f(Wc), G):
                h.W = Wc
                return h.finish(steps)
            gB, gA = G @ A.T, B.T @ G
            if train == "both":
                B, A = B - lr * gB, A - lr * gA
            elif side == "right":
                B = B - lr * gB
            else:
                A = A - lr * gA
            t += 1
        W = W + B @ A  # merge the block
    h.W = W
    return h.finish(steps)


# Named configurations used throughout the experiments ----------------------- #
def rac_lora(prob, r, steps, lr, seed=0, inner=1, **_):
    return chain(prob, r, steps, lr, seed, sketch="right", inner=inner, name="RAC-LoRA")


def bernoulli_lora(prob, r, steps, lr, seed=0, inner=1, p=0.5, **_):
    return chain(prob, r, steps, lr, seed, sketch="bernoulli", p=p, inner=inner,
                 name="Bernoulli-LoRA")


def cola_fixed(prob, r, steps, lr, seed=0, inner=10, **_):
    """Chain of LoRA without randomization: every block restarts from the same (A0, 0)."""
    return chain(prob, r, steps, lr, seed, sketch="right", inner=inner, train="both",
                 resample=False, name="Chain of LoRA (fixed init)")


def cola_random(prob, r, steps, lr, seed=0, inner=10, **_):
    """Chain of LoRA with a fresh random A each block, both factors trained."""
    return chain(prob, r, steps, lr, seed, sketch="right", inner=inner, train="both",
                 resample=True, name="Chain of LoRA (random init)")


def chain_fixed_asym(prob, r, steps, lr, seed=0, inner=1, **_):
    """Asymmetric chain with a fixed sketch: RAC-LoRA minus the randomization."""
    return chain(prob, r, steps, lr, seed, sketch="right", inner=inner, resample=False,
                 name="Asym. chain (fixed A)")


METHODS = {
    "FPFT": fpft,
    "LoRA": lora,
    "Chain of LoRA (fixed init)": cola_fixed,
    "Asym. chain (fixed A)": chain_fixed_asym,
    "Chain of LoRA (random init)": cola_random,
    "RAC-LoRA": rac_lora,
    "Bernoulli-LoRA": bernoulli_lora,
}
