import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from data_loading import load_culture, validate_culture


@pytest.fixture
def culture(culture_csv):
    if not culture_csv.exists():
        pytest.skip(f"culture CSV not found: {culture_csv}")
    return load_culture(culture_csv)


def test_load_shapes(culture):
    n = culture["u"].shape[0]
    assert culture["u"].shape == (n, 2)
    assert culture["s"].shape == (n, 32)
    assert culture["x"].shape == (n, 64)
    assert culture["trial"].shape == (n,)
    assert culture["t"].shape == (n,)
    for key in ("trial", "t", "u", "s", "x"):
        assert np.issubdtype(culture[key].dtype, np.integer), \
            f"{key} dtype is {culture[key].dtype}"


def test_load_value_ranges(culture):
    assert set(np.unique(culture["u"]).tolist()).issubset({0, 1})
    assert set(np.unique(culture["s"]).tolist()).issubset({0, 1})
    assert culture["x"].min() >= 0


def test_n_trials_and_epochs(culture):
    trials, counts = np.unique(culture["trial"], return_counts=True)
    assert len(trials) == 10, f"expected 10 trials, got {len(trials)}"
    assert (counts == 256).all(), \
        f"expected 256 epochs per trial, got {counts.tolist()}"


def test_validate_metrics(culture):
    metrics = validate_culture(culture)
    assert metrics["shape_ok"]
    assert 0.45 <= metrics["rho_estimate"] <= 0.55, \
        f"rho_estimate={metrics['rho_estimate']:.3f}"

    expected = {
        (0, 0): (0.0, 0.0),
        (1, 0): (0.75, 0.25),
        (0, 1): (0.25, 0.75),
        (1, 1): (1.0, 1.0),
    }
    for cond, (e_lo, e_hi) in expected.items():
        m_lo, m_hi = metrics["s_marginals_per_u"][cond]
        assert abs(m_lo - e_lo) < 0.05, \
            f"s_marginals_per_u[{cond}] half1={m_lo:.3f} vs expected {e_lo}"
        assert abs(m_hi - e_hi) < 0.05, \
            f"s_marginals_per_u[{cond}] half2={m_hi:.3f} vs expected {e_hi}"


def test_x_sensible(culture):
    metrics = validate_culture(culture)
    z = metrics["x_zero_fraction"]
    assert 0.4 <= z <= 0.7, f"x_zero_fraction={z:.3f}"

    means = metrics["x_mean_per_u"]
    m00, m01, m10, m11 = means[(0, 0)], means[(0, 1)], means[(1, 0)], means[(1, 1)]
    assert m00 < min(m01, m10), \
        f"mean(0,0)={m00:.3f} not < min(mean(0,1)={m01:.3f}, mean(1,0)={m10:.3f})"
    assert max(m01, m10) < m11, \
        f"max(mean(0,1)={m01:.3f}, mean(1,0)={m10:.3f}) not < mean(1,1)={m11:.3f}"
    # mean(0,1) ≈ mean(1,0): symmetric mixing should produce comparable totals
    assert abs(m01 - m10) < 0.5 * max(m01, m10), \
        f"mean(0,1)={m01:.3f} and mean(1,0)={m10:.3f} differ too much"
