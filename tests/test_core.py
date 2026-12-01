import numpy as np
import pytest

from lora_opt.methods import chain, haar_rows, lora, rac_lora
from lora_opt.problems import LinearRegression, LogisticRegression, TeacherMLP, ToyQuadratic


@pytest.mark.parametrize("make", [
    lambda: LinearRegression(m=6, n=8, N=50, seed=1),
    lambda: LogisticRegression(K=4, d=6, N=100, seed=1),
    lambda: TeacherMLP(d=6, h=5, o=3, N=40, seed=1),
    ToyQuadratic,
])
def test_gradient_matches_finite_differences(make):
    p = make()
    rng = np.random.default_rng(0)
    W = p.W0 + 0.1 * rng.standard_normal(p.shape)
    D = rng.standard_normal(p.shape)
    eps = 1e-6
    fd = (p.f(W + eps * D) - p.f(W - eps * D)) / (2 * eps)
    assert np.isclose(fd, np.sum(p.grad(W) * D), rtol=1e-6, atol=1e-8)


def test_haar_sketch_is_isotropic_projection():
    rng = np.random.default_rng(0)
    n, r = 10, 3
    A = haar_rows(rng, r, n)
    H = A.T @ A
    assert np.allclose(H @ H, H) and np.allclose(H, H.T) and np.isclose(np.trace(H), r)
    sketches = (haar_rows(rng, r, n) for _ in range(20000))
    EH = np.mean([S.T @ S for S in sketches], axis=0)
    assert np.allclose(EH, (r / n) * np.eye(n), atol=0.02)


def test_lora_stalls_at_best_rank_r_and_rac_reaches_fstar():
    p = LinearRegression(m=8, n=12, N=100, kappa=3.0, seed=2)
    r = 2
    fr, _ = p.best_rank_r(r)
    # 0.5/L: at 1/L this instance oscillates with period 2 (LoRA is not L-smooth in (A, B))
    h = lora(p, r=r, steps=4000, lr=0.5 / p.L, seed=0)
    assert abs(h.loss[-1] - fr) < 1e-9 * fr
    assert fr - p.f_star > 1e-2  # the gap is real
    h = rac_lora(p, r=r, steps=4000, lr=1.0 / p.L, seed=0)
    assert h.loss[-1] - p.f_star < 1e-10


def test_fixed_sketch_stays_in_subspace():
    p = LinearRegression(m=5, n=9, N=60, seed=3)
    h = chain(p, r=2, steps=300, lr=1.0 / p.L, seed=0, resample=False)
    rng = np.random.default_rng(0)
    A = haar_rows(rng, 2, 9)  # same first draw as inside `chain`
    D = h.W - p.W0
    assert np.allclose(D @ (np.eye(9) - A.T @ A), 0, atol=1e-10)


def test_isotropic_quadratic_rate_is_exactly_one_minus_r_over_n():
    p = LinearRegression(m=6, n=10, N=80, kappa=1.0, seed=4)
    r, T = 2, 15
    gaps = np.mean([rac_lora(p, r=r, steps=T, lr=1.0, seed=s).loss - p.f_star
                    for s in range(4000)], axis=0)
    expected = (1 - r / 10) ** np.arange(T) * gaps[0]
    assert np.allclose(gaps, expected, rtol=0.05)
