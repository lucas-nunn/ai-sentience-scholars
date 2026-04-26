from __future__ import annotations

"""THRML posterior sampling backend for the four-state in-vitro BSS model.

The NumPy posterior in :mod:`inference` remains the analytic reference. This
module builds the equivalent THRML categorical EBM and estimates q(h | o, A)
with THRML sampling.

Graph representation:
- one free categorical hidden node per observation, with four categories;
- thirty-two clamped categorical observation nodes per observation, with
  categories 0/1;
- a unary hidden factor with weights log prior[k];
- pairwise hidden-observation factors with weights log P(o_i=b | h=k).

In THRML's discrete EBM implementation, factor energy is ``-weight`` for the
active categorical configuration, so log-probability weights produce the desired
Boltzmann distribution. THRML 0.1.3 does not attach category counts to nodes;
the hidden category count is supplied to ``CategoricalGibbsConditional`` and
observation nodes are clamped as uint8 values.
"""

import numpy as np
from numpy.typing import NDArray

try:
    import jax
    import jax.numpy as jnp
    from thrml import (
        Block,
        BlockGibbsSpec,
        CategoricalNode,
        SamplingSchedule,
        sample_states,
    )
    from thrml.factor import FactorSamplingProgram
    from thrml.models import CategoricalEBMFactor, CategoricalGibbsConditional
except ImportError as exc:  # pragma: no cover - exercised only in misconfigured envs
    raise ImportError(
        "thrml_posterior requires the Extropic 'thrml' package. "
        "Install project dependencies with `uv sync` or `uv add thrml`."
    ) from exc

from inference import posterior


_EPS = 1e-6
_N_CONFIGS = 4


def _as_observation_batch(o: NDArray[np.float64]) -> tuple[NDArray[np.uint8], bool]:
    obs = np.asarray(o)
    was_single = obs.ndim == 1
    if was_single:
        obs = obs[None, :]
    if obs.ndim != 2:
        raise ValueError("o must have shape (32,) or (n_epochs, 32)")
    if obs.shape[1] != 32:
        raise ValueError(f"o must have 32 columns, got shape {obs.shape}")
    if not np.all(np.isin(obs, [0, 1])):
        raise ValueError("o must be binary")
    return obs.astype(np.uint8, copy=False), was_single


def _validate_A(A: NDArray[np.float64]) -> NDArray[np.float64]:
    arr = np.asarray(A, dtype=np.float64)
    if arr.shape != (32, _N_CONFIGS):
        raise ValueError(f"A must have shape (32, 4), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("A must contain finite probabilities")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("A entries must be probabilities in [0, 1]")
    return np.clip(arr, _EPS, 1.0 - _EPS)


def _validate_prior(prior: NDArray[np.float64] | None) -> NDArray[np.float64]:
    if prior is None:
        arr = np.full(_N_CONFIGS, 1.0 / _N_CONFIGS, dtype=np.float64)
    else:
        arr = np.asarray(prior, dtype=np.float64)
    if arr.shape != (_N_CONFIGS,):
        raise ValueError(f"prior must have shape (4,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("prior must contain finite probabilities")
    if np.any(arr <= 0.0):
        raise ValueError("prior entries must be strictly positive")
    total = arr.sum()
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("prior must have positive finite mass")
    return arr / total


def _likelihood_weights(A: NDArray[np.float64], n_epochs: int) -> NDArray[np.float32]:
    weights = np.empty((32, _N_CONFIGS, 2), dtype=np.float32)
    weights[:, :, 1] = np.log(A).astype(np.float32)
    weights[:, :, 0] = np.log1p(-A).astype(np.float32)
    return np.tile(weights, (n_epochs, 1, 1))


def _sample_hidden_states(
    obs: NDArray[np.uint8],
    A: NDArray[np.float64],
    prior: NDArray[np.float64],
    n_warmup: int,
    n_samples: int,
    steps_per_sample: int,
    seed: int,
) -> NDArray[np.uint8]:
    n_epochs, n_channels = obs.shape
    hidden_nodes = [CategoricalNode() for _ in range(n_epochs)]
    observation_nodes = [CategoricalNode() for _ in range(n_epochs * n_channels)]

    hidden_per_observation = [
        hidden_nodes[t]
        for t in range(n_epochs)
        for _ in range(n_channels)
    ]

    factors = [
        CategoricalEBMFactor(
            [Block(hidden_nodes)],
            jnp.asarray(
                np.broadcast_to(np.log(prior), (n_epochs, _N_CONFIGS)),
                dtype=jnp.float32,
            ),
        ),
        CategoricalEBMFactor(
            [Block(hidden_per_observation), Block(observation_nodes)],
            jnp.asarray(_likelihood_weights(A, n_epochs), dtype=jnp.float32),
        ),
    ]

    free_blocks = [Block(hidden_nodes)]
    clamped_blocks = [Block(observation_nodes)]
    gibbs_spec = BlockGibbsSpec(free_blocks, clamped_blocks)
    program = FactorSamplingProgram(
        gibbs_spec,
        [CategoricalGibbsConditional(_N_CONFIGS)],
        factors,
        [],
    )

    key = jax.random.key(seed)
    key_init, key_sample = jax.random.split(key, 2)
    init_state = [
        jax.random.randint(
            key_init,
            shape=(n_epochs,),
            minval=0,
            maxval=_N_CONFIGS,
            dtype=jnp.uint8,
        )
    ]
    clamp_state = [jnp.asarray(obs.reshape(n_epochs * n_channels), dtype=jnp.uint8)]
    schedule = SamplingSchedule(
        n_warmup=n_warmup,
        n_samples=n_samples,
        steps_per_sample=steps_per_sample,
    )

    samples = sample_states(
        key_sample,
        program,
        schedule,
        init_state,
        clamp_state,
        [Block(hidden_nodes)],
    )
    return np.asarray(samples[0], dtype=np.uint8)


def thrml_posterior(
    o,
    A,
    prior=None,
    n_warmup: int = 100,
    n_samples: int = 2000,
    steps_per_sample: int = 1,
    seed: int = 0,
) -> NDArray[np.float64]:
    """Estimate q(h | o, A) with THRML categorical Gibbs sampling.

    Parameters follow the existing analytic posterior, except ``prior`` is a
    probability vector rather than log-probabilities.
    """
    if n_warmup < 0:
        raise ValueError("n_warmup must be nonnegative")
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if steps_per_sample <= 0:
        raise ValueError("steps_per_sample must be positive")

    obs, was_single = _as_observation_batch(o)
    A_valid = _validate_A(A)
    prior_valid = _validate_prior(prior)

    samples = _sample_hidden_states(
        obs,
        A_valid,
        prior_valid,
        n_warmup,
        n_samples,
        steps_per_sample,
        seed,
    )
    counts = np.stack(
        [(samples == k).mean(axis=0) for k in range(_N_CONFIGS)],
        axis=-1,
    ).astype(np.float64)
    counts /= counts.sum(axis=-1, keepdims=True)
    return counts[0] if was_single else counts


def compare_thrml_to_analytic(o_batch, A, prior=None, seed: int = 0) -> dict:
    """Compare THRML Monte Carlo posterior estimates with the analytic backend."""
    obs, _ = _as_observation_batch(o_batch)
    prior_valid = _validate_prior(prior)
    log_prior = np.log(prior_valid)

    q_analytic = posterior(obs.astype(float), A, log_prior)
    q_thrml = thrml_posterior(obs, A, prior_valid, seed=seed)

    q_a = np.atleast_2d(q_analytic)
    q_t = np.atleast_2d(q_thrml)
    safe_a = np.clip(q_a, _EPS, 1.0)
    safe_t = np.clip(q_t, _EPS, 1.0)
    kl = np.sum(q_a * (np.log(safe_a) - np.log(safe_t)), axis=-1)
    mae = np.mean(np.abs(q_a - q_t))

    return {
        "mean_kl": float(np.mean(kl)),
        "max_kl": float(np.max(kl)),
        "mean_abs_error": float(mae),
        "q_analytic": q_analytic,
        "q_thrml": q_thrml,
    }
