import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from decoder import (
    Decoder,
    IsomuraFristonDecoder,
    ResidualizedGaussianDecoder,
    confusion_matrix_by_trial,
    mean_posterior_by_true_config,
)
from synthetic import config_index, generate_us


def make_synthetic_spike_data(n_epochs=2560, seed=0):
    """Generate test-only synthetic spikes from sparse stimulation weights."""
    rng = np.random.default_rng(seed)
    u, s = generate_us(n_epochs=n_epochs, a=0.75, rho=0.5, seed=seed)

    weights = np.zeros((64, 32), dtype=float)
    for electrode in range(26):
        channels = rng.choice(np.arange(16), size=4, replace=False)
        weights[electrode, channels] = 1.0
    for electrode in range(26, 52):
        channels = rng.choice(np.arange(16, 32), size=4, replace=False)
        weights[electrode, channels] = 1.0

    lam_baseline = 0.04
    lam_signal = 0.25
    rate = lam_baseline + lam_signal * (s @ weights.T)
    x = rng.poisson(rate).astype(int)
    return u, s, x


def test_fit_partitions_electrodes():
    u, _, x = make_synthetic_spike_data()
    decoder = Decoder().fit(x, u)

    assert decoder.U1_set.size >= 10
    assert decoder.U2_set.size >= 10
    assert set(decoder.U1_set).isdisjoint(set(decoder.U2_set))


def test_predict_shapes():
    u, _, x = make_synthetic_spike_data()
    decoder = Decoder().fit(x, u)
    eps = 1e-6
    q_dish = decoder.predict(x, eps=eps)

    assert q_dish.shape == (x.shape[0], 4)
    assert np.allclose(q_dish.sum(axis=-1), 1.0)
    assert np.all(q_dish >= eps)


def test_predict_recovers_truth_on_synthetic():
    u, _, x = make_synthetic_spike_data()
    decoder = Decoder().fit(x, u)
    q_dish = decoder.predict(x)

    k_true = config_index(u[:, 0], u[:, 1])
    k_pred = np.argmax(q_dish, axis=-1)
    accuracy = (k_pred == k_true).mean()
    assert accuracy > 0.85


def test_confusion_and_posterior_diagnostics_use_config_index_order():
    u = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    trials = np.array([1, 1, 11, 11])
    q = np.eye(4)

    by_trial = confusion_matrix_by_trial(q, u, trials, normalize=False)
    assert by_trial[1][0, 0] == 1
    assert by_trial[1][1, 1] == 1
    assert by_trial[11][2, 2] == 1
    assert by_trial[11][3, 3] == 1

    posterior_mass = mean_posterior_by_true_config(q, u)
    assert np.array_equal(posterior_mass, np.eye(4))


def test_residualized_gaussian_predict_shapes():
    u, s, x = make_synthetic_spike_data()
    rng = np.random.default_rng(1)
    x_residual = x.copy()
    x_residual[:, :20] += rng.poisson(0.7 * u[:, [0]])
    x_residual[:, 20:40] += rng.poisson(0.7 * u[:, [1]])

    decoder = ResidualizedGaussianDecoder().fit(x_residual, u, s)
    q_dish = decoder.predict(x_residual, s)

    assert q_dish.shape == (x.shape[0], 4)
    assert np.allclose(q_dish.sum(axis=-1), 1.0)
    assert np.all(q_dish >= 1e-6)
    assert decoder.U1_set.size > 0
    assert decoder.U2_set.size > 0


def test_isomura_friston_decoder_learning_curve_and_shapes():
    u, s, x = make_synthetic_spike_data()
    n_epochs = x.shape[0]
    gain = np.linspace(0.0, 3.0, n_epochs)
    x_learning = x.copy()
    x_learning[:, :16] += np.rint(gain[:, None] * u[:, [0]]).astype(int)
    x_learning[:, 16:32] += np.rint(gain[:, None] * u[:, [1]]).astype(int)

    decoder = IsomuraFristonDecoder().fit(x_learning, u, s)
    q_dish = decoder.predict(x_learning, u)

    assert q_dish.shape == (n_epochs, 4)
    assert np.allclose(q_dish.sum(axis=-1), 1.0)
    assert np.all(q_dish >= 1e-6)
    assert decoder.learning_curves_[0, -256:].mean() > decoder.learning_curves_[0, :256].mean()
    assert decoder.learning_curves_[1, -256:].mean() > decoder.learning_curves_[1, :256].mean()
