import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from synthetic import generate_us, marginal_stats, true_likelihood


def test_seed_reproducibility():
    u1, s1 = generate_us(100, seed=0)
    u2, s2 = generate_us(100, seed=0)
    assert np.array_equal(u1, u2) and np.array_equal(s1, s2)
    u3, s3 = generate_us(100, seed=1)
    assert not np.array_equal(u1, u3)


def test_shapes_and_dtypes():
    u, s = generate_us(50)
    assert u.shape == (50, 2)
    assert s.shape == (50, 32)
    assert set(np.unique(u)).issubset({0, 1})
    assert set(np.unique(s)).issubset({0, 1})


def test_marginal_stats_match_truth():
    u, s = generate_us(100_000, a=0.75, seed=42)
    A_true = true_likelihood(a=0.75)
    for k, cond in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
        mask = (u[:, 0] == cond[0]) & (u[:, 1] == cond[1])
        emp = s[mask].mean(axis=0)
        assert np.allclose(emp, A_true[:, k], atol=0.01), (
            f"condition {cond}: max err {np.abs(emp - A_true[:, k]).max():.4f}"
        )


def test_per_condition_means():
    u, s = generate_us(10_000, a=0.75, seed=0)
    stats = marginal_stats(u, s)
    tol = 0.02
    assert abs(stats[(0, 0)]["half1"] - 0.00) < tol
    assert abs(stats[(0, 0)]["half2"] - 0.00) < tol
    assert abs(stats[(1, 0)]["half1"] - 0.75) < tol
    assert abs(stats[(1, 0)]["half2"] - 0.25) < tol
    assert abs(stats[(0, 1)]["half1"] - 0.25) < tol
    assert abs(stats[(0, 1)]["half2"] - 0.75) < tol
    assert abs(stats[(1, 1)]["half1"] - 1.00) < tol
    assert abs(stats[(1, 1)]["half2"] - 1.00) < tol


def test_extreme_a():
    u, s = generate_us(1_000, a=1.0, seed=0)
    assert np.all(s[:, :16] == u[:, 0:1])
    assert np.all(s[:, 16:] == u[:, 1:2])

    u2, s2 = generate_us(50_000, a=0.5, seed=7)
    stats = marginal_stats(u2, s2)
    for cond in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        h1, h2 = stats[cond]["half1"], stats[cond]["half2"]
        assert abs(h1 - h2) < 0.03, (
            f"a=0.5, condition {cond}: half1={h1:.3f} half2={h2:.3f}"
        )
