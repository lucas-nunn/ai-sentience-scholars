import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from learning import align_columns, dirichlet_to_A, init_dirichlet, train, update_dirichlet
from synthetic import generate_us, true_likelihood


def test_init_dirichlet_shape_and_value():
    alpha = init_dirichlet(32, 4, 2.5)
    assert alpha.shape == (32, 2, 4)
    assert np.all(alpha == 2.5)


def test_dirichlet_to_A_uniform_prior():
    A = dirichlet_to_A(init_dirichlet(32, 4, 1.0))
    assert A.shape == (32, 4)
    assert np.allclose(A, 0.5, atol=1e-8)


def test_update_dirichlet_increments_correctly():
    n_ch = 8
    alpha = np.zeros((n_ch, 2, 4))
    o = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    q_h = np.array([0.1, 0.2, 0.3, 0.4])
    update_dirichlet(alpha, o, q_h)
    for i, obs in enumerate(o):
        b = int(obs)
        assert np.allclose(alpha[i, b, :], q_h), \
            f"channel {i}: expected alpha[:,{b},:]=q_h"
        assert np.allclose(alpha[i, 1 - b, :], 0.0), \
            f"channel {i}: expected alpha[:,{1-b},:]=0"


def test_train_shapes():
    _, s = generate_us(100, a=0.75, seed=0)
    result = train(s.astype(float))
    assert result["A_history"].shape == (101, 32, 4)
    assert result["q_history"].shape == (100, 4)
    assert result["alpha_final"].shape == (32, 2, 4)


def test_parameter_recovery():
    N = 25_600
    _, s = generate_us(N, a=0.75, seed=0)
    result = train(s.astype(float))
    A_final = result["A_history"][-1]
    A_true = true_likelihood(a=0.75)
    A_aligned = align_columns(A_final, A_true)
    rel_err = np.linalg.norm(A_aligned - A_true, "fro") / np.linalg.norm(A_true, "fro")
    assert rel_err < 0.05, f"relative Frobenius error {rel_err:.4f} >= 0.05"


def test_alignment_symmetry():
    A_true = true_likelihood(a=0.75)

    # (a) idempotence: applying align_columns twice gives the same result
    rng = np.random.default_rng(0)
    A_noisy = A_true + 0.01 * rng.standard_normal(A_true.shape)
    once = align_columns(A_noisy, A_true)
    twice = align_columns(once, A_true)
    assert np.array_equal(once, twice), "align_columns is not idempotent"

    # (b) already-aligned matrix is returned unchanged (Frobenius distance preserved)
    A_close = A_true + 0.001 * rng.standard_normal(A_true.shape)
    aligned = align_columns(A_close, A_true)
    assert np.allclose(aligned, A_close), \
        "align_columns altered an already-aligned matrix"
    assert np.isclose(
        np.linalg.norm(aligned - A_true, "fro"),
        np.linalg.norm(A_close - A_true, "fro"),
    )

    # (c) align_columns recovers A_true exactly across a representative set
    # of column permutations (identity, (1,2)-swap, the (3,0,2,1) cycle from
    # the empirical seed-1 case, and a third non-trivial permutation).
    test_perms = [
        (0, 1, 2, 3),  # identity
        (0, 2, 1, 3),  # (1,2)-swap
        (3, 0, 2, 1),  # seed-1 case
        (0, 2, 3, 1),  # seed-3 case
        (3, 2, 1, 0),  # full reversal
    ]
    for perm in test_perms:
        A_permuted = A_true[:, list(perm)]
        recovered = align_columns(A_permuted, A_true)
        assert np.array_equal(recovered, A_true), \
            f"align_columns failed to recover A_true under permutation {perm}"

    # (d) input is not mutated
    A_permuted = A_true[:, [3, 0, 2, 1]]
    A_permuted_before = A_permuted.copy()
    align_columns(A_permuted, A_true)
    assert np.array_equal(A_permuted, A_permuted_before), \
        "align_columns mutated its input"


def test_free_energy_decreases():
    from free_energy import free_energy as fe

    N = 25_600
    _, s = generate_us(N, a=0.75, seed=0)
    o_stream = s.astype(float)
    result = train(o_stream)
    F_per_epoch = np.array([
        fe(o_stream[t], result["q_history"][t], result["A_history"][t])["F"]
        for t in range(N)
    ])
    # A_history[0] is exactly 0.5 (b-symmetric Gamma init), so F[:3] ≈ 22 nats.
    # After convergence (~epoch 1000+), F plateaus near 10 nats.
    early = float(F_per_epoch[:3].mean())
    later = float(F_per_epoch[N - 1000:].mean())
    assert later < early / 2, \
        f"F failed to decrease: early={early:.2f}, later={later:.2f}"


def test_starts_at_uniform():
    _, s = generate_us(10, a=0.75, seed=0)
    result = train(s.astype(float))
    assert np.allclose(result["A_history"][0], 0.5, atol=1e-8)


def test_alpha_monotone_nondecreasing():
    from inference import posterior as inf_posterior

    _, s = generate_us(10, a=0.75, seed=0)
    o_stream = s.astype(float)
    alpha = init_dirichlet(32, 4, 1.0)
    for t in range(10):
        alpha_before = alpha.copy()
        A_t = dirichlet_to_A(alpha)
        q_t = inf_posterior(o_stream[t], A_t)
        update_dirichlet(alpha, o_stream[t], q_t)
        assert np.all(alpha >= alpha_before), \
            f"alpha decreased at epoch {t}"
