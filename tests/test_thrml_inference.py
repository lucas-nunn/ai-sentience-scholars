import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from synthetic import generate_us, true_likelihood
from thrml_inference import compare_thrml_to_analytic, thrml_posterior


def test_thrml_posterior_shape_single_observation():
    A_true = true_likelihood(a=0.75)
    _, s = generate_us(1, a=0.75, seed=0)
    q = thrml_posterior(s[0].astype(float), A_true, n_warmup=20, n_samples=500, seed=1)
    assert q.shape == (4,)
    assert np.all(np.isfinite(q))
    assert np.all(q >= 0.0)
    assert np.allclose(q.sum(), 1.0)


def test_thrml_posterior_shape_batch():
    A_true = true_likelihood(a=0.75)
    _, s = generate_us(10, a=0.75, seed=1)
    q = thrml_posterior(s.astype(float), A_true, n_warmup=20, n_samples=500, seed=2)
    assert q.shape == (10, 4)
    assert np.allclose(q.sum(axis=-1), 1.0)


def test_thrml_matches_analytic_on_synthetic_batch():
    A_true = true_likelihood(a=0.75)
    _, s = generate_us(100, a=0.75, seed=2)
    result = compare_thrml_to_analytic(s.astype(float), A_true, seed=3)
    assert result["mean_kl"] < 0.03
    assert result["mean_abs_error"] < 0.05


def test_thrml_seed_reproducibility():
    rng = np.random.default_rng(4)
    A = rng.uniform(0.15, 0.85, (32, 4))
    o = rng.integers(0, 2, 32).astype(float)
    q1 = thrml_posterior(o, A, n_warmup=10, n_samples=600, seed=123)
    q2 = thrml_posterior(o, A, n_warmup=10, n_samples=600, seed=123)
    q3 = thrml_posterior(o, A, n_warmup=10, n_samples=600, seed=124)
    np.testing.assert_array_equal(q1, q2)
    assert q3.shape == q1.shape
