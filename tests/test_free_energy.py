import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from free_energy import accuracy, complexity, free_energy, mean_field_complexity
from inference import log_marginal, posterior
from synthetic import generate_us, true_likelihood


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _random_A(rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(0.1, 0.9, (32, 4))


def _random_o(rng: np.random.Generator, n: int | None = None) -> np.ndarray:
    shape = (32,) if n is None else (n, 32)
    return rng.integers(0, 2, shape).astype(float)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_shapes():
    rng = np.random.default_rng(0)
    A = _random_A(rng)
    o_single = _random_o(rng)
    o_batch = _random_o(rng, 50)
    q_single = np.ones(4) / 4
    q_batch = np.tile(q_single, (50, 1))

    # Single epoch → scalar (0-d)
    assert accuracy(o_single, q_single, A).shape == ()
    assert complexity(q_single).shape == ()
    assert mean_field_complexity(q_single).shape == ()
    fe_s = free_energy(o_single, q_single, A)
    assert fe_s["F"].shape == ()
    assert fe_s["accuracy"].shape == ()
    assert fe_s["complexity"].shape == ()

    # Batched → (n_epochs,)
    assert accuracy(o_batch, q_batch, A).shape == (50,)
    assert complexity(q_batch).shape == (50,)
    assert mean_field_complexity(q_batch).shape == (50,)
    fe_b = free_energy(o_batch, q_batch, A)
    assert fe_b["F"].shape == (50,)


def test_variational_identity():
    """F(o, posterior, A) == -log P(o|A) to within numerical precision."""
    for a in [0.55, 0.65, 0.75, 0.85, 0.95]:
        A = true_likelihood(a)
        for seed in range(10):
            _, s = generate_us(n_epochs=20, a=a, seed=seed)
            o = s.astype(float)
            q_h = posterior(o, A)
            F = free_energy(o, q_h, A)["F"]
            lm = -log_marginal(o, A)
            np.testing.assert_allclose(F, lm, atol=1e-8,
                err_msg=f"identity failed for a={a}, seed={seed}")


def test_variational_bound():
    """Uniform q_h gives F >= -log P(o|A); allow <=1% near-equality."""
    for a in [0.65, 0.75, 0.85]:
        A = true_likelihood(a)
        for seed in range(10):
            _, s = generate_us(n_epochs=50, a=a, seed=seed)
            o = s.astype(float)
            q_unif = np.full((len(o), 4), 0.25)
            F = free_energy(o, q_unif, A)["F"]
            lm = -log_marginal(o, A)
            gap = F - lm
            strictly_above = gap > 1e-6
            assert strictly_above.mean() >= 0.99, (
                f"bound violated too often: {(~strictly_above).sum()} / {len(o)} "
                f"epochs not strictly above (a={a}, seed={seed})"
            )


def test_complexity_zero_at_uniform():
    q_unif = np.full(4, 0.25)
    assert abs(float(complexity(q_unif))) < 1e-10
    q_batch = np.tile(q_unif, (100, 1))
    assert np.all(np.abs(complexity(q_batch)) < 1e-10)


def test_complexity_positive():
    rng = np.random.default_rng(7)
    for _ in range(20):
        raw = rng.dirichlet(np.ones(4) * 0.5)
        # skip near-uniform draws
        if np.max(raw) - np.min(raw) < 0.01:
            continue
        assert float(complexity(raw)) > 0.0


def test_accuracy_decomposes_correctly():
    rng = np.random.default_rng(3)
    A = _random_A(rng)
    o = _random_o(rng, 200)
    q_h = rng.dirichlet(np.ones(4), size=200)
    fe = free_energy(o, q_h, A)
    np.testing.assert_allclose(fe["F"], fe["accuracy"] + fe["complexity"], atol=1e-12)


def test_mean_field_close_to_full():
    """Mean-field and full complexity are within 0.05 nats on average for a=0.75."""
    A = true_likelihood(a=0.75)
    _, s = generate_us(n_epochs=2000, a=0.75, seed=42)
    o = s.astype(float)
    q_h = posterior(o, A)
    full = complexity(q_h)
    mf = mean_field_complexity(q_h)
    mean_diff = float(np.abs(full - mf).mean())
    assert mean_diff < 0.05, f"mean |full - mean_field| = {mean_diff:.4f} > 0.05"
