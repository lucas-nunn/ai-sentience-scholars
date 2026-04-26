import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from inference import log_likelihood, log_marginal, posterior


def test_posterior_sums_to_one():
    rng = np.random.default_rng(0)
    A = rng.uniform(0.1, 0.9, (32, 4))
    o = rng.integers(0, 2, (100, 32)).astype(float)
    q = posterior(o, A)
    assert np.allclose(q.sum(axis=-1), 1.0, atol=1e-10)


def test_posterior_shape():
    rng = np.random.default_rng(1)
    A = rng.uniform(0.1, 0.9, (32, 4))
    assert posterior(rng.integers(0, 2, 32).astype(float), A).shape == (4,)
    assert posterior(rng.integers(0, 2, (50, 32)).astype(float), A).shape == (50, 4)


def test_posterior_uniform_when_A_uniform():
    A = np.full((32, 4), 0.5)
    o = np.random.default_rng(2).integers(0, 2, (100, 32)).astype(float)
    assert np.allclose(posterior(o, A), 0.25, atol=1e-10)


def test_posterior_peaks_at_truth():
    from synthetic import generate_us, true_likelihood

    u, s = generate_us(10_000, a=0.75, seed=0)
    A_true = true_likelihood(a=0.75)

    # k encodes (u1, u2): k = u1*2 + u2  →  0=(0,0), 1=(0,1), 2=(1,0), 3=(1,1)
    true_k = u[:, 0] + 2 * u[:, 1]
    not_00 = true_k != 0   # exclude (0,0): all-zeros obs is degenerate for this check

    q = posterior(s[not_00].astype(float), A_true)
    acc = (np.argmax(q, axis=-1) == true_k[not_00]).mean()
    assert acc > 0.95, f"argmax accuracy {acc:.3f} < 0.95"


def test_log_marginal_consistency():
    rng = np.random.default_rng(5)
    A = rng.uniform(0.1, 0.9, (32, 4))
    o = rng.integers(0, 2, (100, 32)).astype(float)
    log_prior = np.log(np.array([0.1, 0.2, 0.3, 0.4]))

    lm = log_marginal(o, A, log_prior)
    expected = logsumexp(log_likelihood(o, A) + log_prior, axis=-1)
    assert np.allclose(lm, expected, atol=1e-10)
