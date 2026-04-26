from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from learning import dirichlet_to_A, update_dirichlet
from thrml_inference import thrml_posterior


def train_thrml(
    o_stream,
    alpha_0: float = 1.0,
    prior=None,
    n_warmup: int = 50,
    n_samples: int = 500,
    steps_per_sample: int = 1,
    seed: int = 0,
) -> dict[str, NDArray[np.float64]]:
    """Sequential Dirichlet learning using THRML posterior samples.

    This mirrors :func:`learning.train`: the Dirichlet update remains NumPy, but
    each epoch's q(h | o_t, A_t) is estimated by ``thrml_posterior`` using the
    current likelihood matrix A_t.
    """
    stream = np.asarray(o_stream, dtype=np.float64)
    if stream.ndim != 2:
        raise ValueError("o_stream must have shape (n_epochs, n_channels)")
    if stream.shape[1] != 32:
        raise ValueError(f"o_stream must have 32 columns, got {stream.shape}")
    if not np.all(np.isin(stream, [0, 1])):
        raise ValueError("o_stream must be binary")

    n_epochs, n_channels = stream.shape
    rng = np.random.default_rng(seed)
    base = rng.gamma(alpha_0, 1.0, size=(n_channels, 4))
    alpha = np.stack([base, base], axis=1)
    sample_seeds = rng.integers(0, np.iinfo(np.int32).max, size=n_epochs)

    A_history = np.empty((n_epochs + 1, n_channels, 4))
    q_history = np.empty((n_epochs, 4))

    for t in range(n_epochs):
        A_t = dirichlet_to_A(alpha)
        A_history[t] = A_t
        q_t = thrml_posterior(
            stream[t],
            A_t,
            prior=prior,
            n_warmup=n_warmup,
            n_samples=n_samples,
            steps_per_sample=steps_per_sample,
            seed=int(sample_seeds[t]),
        )
        q_history[t] = q_t
        update_dirichlet(alpha, stream[t], q_t)

    A_history[n_epochs] = dirichlet_to_A(alpha)
    return {"A_history": A_history, "q_history": q_history, "alpha_final": alpha}
