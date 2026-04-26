from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp

_LOG_UNIFORM: NDArray[np.float64] = np.full(4, np.log(0.25))


def log_likelihood(
    o: NDArray[np.float64],
    A: NDArray[np.float64],
) -> NDArray[np.float64]:
    A = np.clip(A, 1e-6, 1 - 1e-6)
    o2 = np.atleast_2d(o)                                    # (n_epochs, 32)
    log_lik = o2 @ np.log(A) + (1 - o2) @ np.log(1 - A)    # (n_epochs, 4)
    return log_lik.squeeze(axis=0) if o.ndim == 1 else log_lik


def posterior(
    o: NDArray[np.float64],
    A: NDArray[np.float64],
    log_prior: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    if log_prior is None:
        log_prior = _LOG_UNIFORM
    log_p = log_likelihood(o, A) + log_prior                 # (..., 4)
    log_z = logsumexp(log_p, axis=-1, keepdims=True)
    return np.exp(log_p - log_z)


def log_marginal(
    o: NDArray[np.float64],
    A: NDArray[np.float64],
    log_prior: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    if log_prior is None:
        log_prior = _LOG_UNIFORM
    return logsumexp(log_likelihood(o, A) + log_prior, axis=-1)
