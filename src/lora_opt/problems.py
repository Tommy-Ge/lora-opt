"""Test problems over a single weight matrix W in R^{m x n}.

Each problem exposes the loss f(W), its gradient, the "pre-trained" starting point W0
and, where it can be computed, the full-parameter optimum f*. That is what makes it
possible to measure exactly how far a low-rank method is from full-parameter
fine-tuning (FPFT).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize


@dataclass
class Problem:
    name: str
    W0: np.ndarray
    L: float  # smoothness constant in Frobenius norm (upper bound)
    mu: float = 0.0  # strong-convexity / PL constant (0 if unknown)
    f_star: float | None = None
    W_star: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return self.W0.shape

    def f(self, W: np.ndarray) -> float:  # pragma: no cover - abstract
        raise NotImplementedError

    def grad(self, W: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# 1. Multi-output linear regression (strongly convex quadratic)
# --------------------------------------------------------------------------- #
class LinearRegression(Problem):
    """f(W) = 1/(2N) ||X W^T - Y||_F^2 with W in R^{m x n}, X in R^{N x n}.

    X is built so that its empirical covariance Sigma = X^T X / N has an exactly known
    spectrum spread geometrically over [1, kappa]; hence L = kappa and mu = 1 exactly.
    The target is W0 + Delta with a dense (full-rank) Delta, so the FPFT optimum is
    *not* reachable by any rank-r update with r < min(m, n).
    """

    def __init__(self, m=20, n=40, N=400, kappa=10.0, noise=0.1, delta_scale=1.0, seed=0):
        rng = np.random.default_rng(seed)
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        Z, _ = np.linalg.qr(rng.standard_normal((N, n)))  # Z^T Z = I_n
        s = np.geomspace(1.0, kappa, n)
        X = np.sqrt(N) * Z @ np.diag(np.sqrt(s)) @ Q.T  # X^T X / N = Q diag(s) Q^T
        W0 = rng.standard_normal((m, n)) / np.sqrt(n)
        Delta = delta_scale * rng.standard_normal((m, n)) / np.sqrt(n)
        Y = X @ (W0 + Delta).T + noise * rng.standard_normal((N, m))

        self.X, self.Y, self.N = X, Y, N
        self.Sigma = X.T @ X / N
        self.XtY = X.T @ Y / N  # n x m
        W_star = np.linalg.solve(self.Sigma, self.XtY).T
        super().__init__(
            name=f"linreg(m={m},n={n},kappa={kappa:g})",
            W0=W0, L=float(s.max()), mu=float(s.min()), W_star=W_star,
            info=dict(m=m, n=n, N=N, kappa=kappa, noise=noise),
        )
        self.f_star = self.f(W_star)

    def f(self, W):
        R = self.X @ W.T - self.Y
        return 0.5 * float(np.sum(R * R)) / self.N

    def grad(self, W):
        return W @ self.Sigma - self.XtY.T

    def best_rank_r(self, r: int) -> tuple[float, np.ndarray]:
        """Exact optimum of f over {W0 + Delta : rank(Delta) <= r}.

        This is reduced-rank regression: fit OLS to the residual target, then project the
        fitted values onto their top-r right singular vectors (Eckart-Young on X Delta^T).
        """
        R = self.Y - self.X @ self.W0.T
        D_ols = np.linalg.solve(self.Sigma, self.X.T @ R / self.N).T  # m x n
        _, _, Vt = np.linalg.svd(self.X @ D_ols.T, full_matrices=False)
        Vr = Vt[:r].T  # m x r
        W = self.W0 + Vr @ Vr.T @ D_ols
        return self.f(W), W


# --------------------------------------------------------------------------- #
# 2. Multinomial logistic regression with L2 (strongly convex, non-quadratic)
# --------------------------------------------------------------------------- #
def _softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


class LogisticRegression(Problem):
    """f(W) = mean_i CE(softmax(W x_i), y_i) + lam/2 ||W||_F^2, W in R^{K x d}.

    W0 is the teacher of a "source" task; the labels of the fine-tuning task come from
    a shifted teacher W0 + Delta with a dense Delta. f* is computed with L-BFGS to
    gradient norm ~1e-11.
    """

    def __init__(self, K=10, d=50, N=2000, lam=1e-2, temp=3.0, delta_scale=1.0, seed=0):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((N, d))
        W0 = temp * rng.standard_normal((K, d)) / np.sqrt(d)
        Wt = W0 + delta_scale * temp * rng.standard_normal((K, d)) / np.sqrt(d)
        P = _softmax(X @ Wt.T)
        y = np.array([rng.choice(K, p=p) for p in P])
        self.X, self.y, self.N, self.lam = X, y, N, lam
        self.Yoh = np.eye(K)[y]
        # softmax Hessian <= 1/2 I, so L <= lambda_max(X^T X / N) / 2 + lam
        L = 0.5 * np.linalg.eigvalsh(X.T @ X / N).max() + lam
        super().__init__(
            name=f"logreg(K={K},d={d},lam={lam:g})", W0=W0, L=float(L), mu=lam,
            info=dict(K=K, d=d, N=N, lam=lam),
        )
        res = minimize(
            lambda w: (self.f(w.reshape(K, d)), self.grad(w.reshape(K, d)).ravel()),
            W0.ravel(), jac=True, method="L-BFGS-B",
            options=dict(maxiter=20000, maxcor=50, gtol=1e-12, ftol=0.0),
        )
        self.W_star = res.x.reshape(K, d)
        self.f_star = self.f(self.W_star)
        self.info["f_star_gradnorm"] = float(np.linalg.norm(self.grad(self.W_star)))

    def f(self, W):
        Z = self.X @ W.T
        Z = Z - Z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(Z).sum(axis=1))
        ce = np.mean(lse - Z[np.arange(self.N), self.y])
        return float(ce + 0.5 * self.lam * np.sum(W * W))

    def grad(self, W):
        P = _softmax(self.X @ W.T)
        return (P - self.Yoh).T @ self.X / self.N + self.lam * W


# --------------------------------------------------------------------------- #
# 3. Two-layer tanh network, adapting the hidden layer (non-convex, f* = 0)
# --------------------------------------------------------------------------- #
class TeacherMLP(Problem):
    """f(W1) = 1/(2N) || tanh(X W1^T) W2^T - Y ||_F^2 with W2 frozen.

    Y is produced by a teacher with hidden weights W0 + Delta (dense Delta) and the same
    W2, so the problem is non-convex yet realizable: f* = 0 is attained by FPFT.
    The smoothness constant is not available in closed form; L is left as NaN and
    stepsizes are tuned on FPFT instead.
    """

    def __init__(self, d=32, h=32, o=8, N=500, delta_scale=1.0, seed=0):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((N, d))
        W0 = rng.standard_normal((h, d)) / np.sqrt(d)
        W2 = rng.standard_normal((o, h)) / np.sqrt(h)
        Wt = W0 + delta_scale * rng.standard_normal((h, d)) / np.sqrt(d)
        self.X, self.W2, self.N = X, W2, N
        self.Y = np.tanh(X @ Wt.T) @ W2.T
        super().__init__(
            name=f"mlp(d={d},h={h},o={o})", W0=W0, L=float("nan"), f_star=0.0, W_star=Wt,
            info=dict(d=d, h=h, o=o, N=N),
        )

    def f(self, W):
        R = np.tanh(self.X @ W.T) @ self.W2.T - self.Y
        return 0.5 * float(np.sum(R * R)) / self.N

    def grad(self, W):
        H = np.tanh(self.X @ W.T)  # N x h
        R = H @ self.W2.T - self.Y  # N x o
        return ((R @ self.W2) * (1.0 - H * H)).T @ self.X / self.N


# --------------------------------------------------------------------------- #
# 0. The 3 x 3 quadratic used as the motivating example in the RAC-LoRA paper
# --------------------------------------------------------------------------- #
class ToyQuadratic(Problem):
    """f(W) = 1/2 x^T M x + b^T x with x = vec(W) in R^9, M = diag(10, 1, ..., 1), b = 1.

    L = 10, mu = 1, x* = -M^{-1} b. W0 = 0. (The paper writes x^T M x and states L = 10,
    which matches the 1/2-scaled form used here.)
    """

    def __init__(self):
        self.M = np.ones(9)
        self.M[0] = 10.0
        self.b = np.ones(9)
        x_star = -self.b / self.M
        super().__init__(name="toy-quadratic(3x3)", W0=np.zeros((3, 3)), L=10.0, mu=1.0,
                         W_star=x_star.reshape(3, 3))
        self.f_star = self.f(self.W_star)

    def f(self, W):
        x = W.ravel()
        return float(0.5 * x @ (self.M * x) + self.b @ x)

    def grad(self, W):
        return (self.M * W.ravel() + self.b).reshape(W.shape)
