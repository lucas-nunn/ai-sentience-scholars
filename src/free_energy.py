from __future__ import annotations
import numpy as np
from numpy.typing import NDArray

_LOG_UNIFORM: NDArray[np.float64] = np.full(4, np.log(0.25))


def accuracy(
    o: NDArray[np.float64],
    q_h: NDArray[np.float64],
    A: NDArray[np.float64],
) -> NDArray[np.float64]:
    A = np.clip(A, 1e-6, 1 - 1e-6)
    o2, q2 = np.atleast_2d(o), np.atleast_2d(q_h)
    log_lik = o2 @ np.log(A) + (1 - o2) @ np.log(1 - A)  # (n, 4)
    acc = -np.einsum("nk,nk->n", q2, log_lik)             # (n,)
    return acc.squeeze(axis=0) if o.ndim == 1 else acc


def complexity(
    q_h: NDArray[np.float64],
    log_prior: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    if log_prior is None:
        log_prior = _LOG_UNIFORM
    q2 = np.atleast_2d(q_h)
    safe_q = np.where(q2 > 0, q2, 1.0)
    log_q = np.where(q2 > 0, np.log(safe_q), 0.0)
    kl = np.einsum("nk,nk->n", q2, log_q - log_prior)
    return kl.squeeze(axis=0) if q_h.ndim == 1 else kl


def mean_field_complexity(
    q_h: NDArray[np.float64],
    prior_marginal: float = 0.5,
) -> NDArray[np.float64]:
    q2 = np.atleast_2d(q_h)
    # k=0:(0,0), k=1:(0,1), k=2:(1,0), k=3:(1,1)
    q_m = np.stack([q2[:, 2] + q2[:, 3], q2[:, 1] + q2[:, 3]], axis=1)  # (n, 2)
    log_p, log_1p = np.log(prior_marginal), np.log(1.0 - prior_marginal)
    safe_q = np.where(q_m > 0, q_m, 1.0)
    safe_1q = np.where(1 - q_m > 0, 1 - q_m, 1.0)
    lq = np.where(q_m > 0, np.log(safe_q), 0.0)
    lq1 = np.where(1 - q_m > 0, np.log(safe_1q), 0.0)
    mf = (q_m * (lq - log_p) + (1 - q_m) * (lq1 - log_1p)).sum(axis=-1)
    return mf.squeeze(axis=0) if q_h.ndim == 1 else mf


def free_energy(
    o: NDArray[np.float64],
    q_h: NDArray[np.float64],
    A: NDArray[np.float64],
    log_prior: NDArray[np.float64] | None = None,
) -> dict[str, NDArray[np.float64]]:
    acc = accuracy(o, q_h, A)
    comp = complexity(q_h, log_prior)
    return {"F": acc + comp, "accuracy": acc, "complexity": comp}
