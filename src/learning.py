from __future__ import annotations
from itertools import permutations

import numpy as np
from numpy.typing import NDArray
from inference import posterior


def init_dirichlet(
    n_channels: int = 32,
    n_configs: int = 4,
    alpha_0: float = 1.0,
) -> NDArray[np.float64]:
    return np.full((n_channels, 2, n_configs), alpha_0)


def dirichlet_to_A(
    alpha: NDArray[np.float64],
    eps: float = 1e-6,
) -> NDArray[np.float64]:
    A = alpha[:, 1, :] / (alpha[:, 0, :] + alpha[:, 1, :])
    return np.clip(A, eps, 1 - eps)


def update_dirichlet(
    alpha: NDArray[np.float64],
    o: NDArray[np.float64],
    q_h: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Update alpha in-place; return alpha for convenience."""
    alpha[np.arange(len(o)), o.astype(int), :] += q_h
    return alpha


def align_columns(
    A_estimated: NDArray[np.float64],
    A_reference: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return A_estimated with columns permuted to minimise Frobenius distance
    to A_reference. With a uniform prior the likelihood is invariant under any
    permutation of the 4 hidden-config column labels, so we brute-force search
    all 24 permutations and return the best-matching one."""
    n_cols = A_estimated.shape[1]
    best_perm = tuple(range(n_cols))
    best_dist = np.inf
    for perm in permutations(range(n_cols)):
        d = np.linalg.norm(A_estimated[:, list(perm)] - A_reference, "fro")
        if d < best_dist:
            best_dist = d
            best_perm = perm
    return A_estimated[:, list(best_perm)].copy()


def train(
    o_stream: NDArray[np.float64],
    alpha_0: float = 1.0,
    log_prior: NDArray[np.float64] | None = None,
    seed: int = 0,
) -> dict[str, NDArray[np.float64]]:
    n_epochs, n_channels = o_stream.shape
    rng = np.random.default_rng(seed)
    # Gamma base: symmetric in b so dirichlet_to_A gives exactly 0.5,
    # but random per (i, k) — this breaks k-symmetry so the EM update
    # can make progress from the first epoch onward.
    base = rng.gamma(alpha_0, 1.0, size=(n_channels, 4))
    alpha = np.stack([base, base], axis=1)  # alpha[:,0,k] == alpha[:,1,k] == base[:,k]
    A_history = np.empty((n_epochs + 1, n_channels, 4))
    q_history = np.empty((n_epochs, 4))
    for t in range(n_epochs):
        A_t = dirichlet_to_A(alpha)
        A_history[t] = A_t
        q_t = posterior(o_stream[t], A_t, log_prior)
        q_history[t] = q_t
        update_dirichlet(alpha, o_stream[t], q_t)
    A_history[n_epochs] = dirichlet_to_A(alpha)
    return {"A_history": A_history, "q_history": q_history, "alpha_final": alpha}
