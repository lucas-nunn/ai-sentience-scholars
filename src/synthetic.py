from __future__ import annotations
import numpy as np
from numpy.typing import NDArray


def generate_us(
    n_epochs: int,
    a: float = 0.75,
    rho: float = 0.5,
    n_channels: int = 32,
    seed: int = 0,
) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
    rng = np.random.default_rng(seed)
    u = rng.binomial(1, rho, size=(n_epochs, 2))
    # pref[i] = 0 (source u1) for first half, 1 (source u2) for second half
    pref = (np.arange(n_channels) >= n_channels // 2).astype(int)
    p_s = a * u[:, pref] + (1 - a) * u[:, 1 - pref]
    s = rng.binomial(1, p_s)
    return u, s


def config_index(u_1: int, u_2: int) -> int:
    """Canonical mapping (h_1, h_2) -> k. Single source of truth for column order."""
    return 2 * u_1 + u_2


def index_to_config(k: int) -> tuple[int, int]:
    """Inverse of config_index."""
    return (k // 2, k % 2)


def true_likelihood(a: float = 0.75, n_channels: int = 32) -> NDArray[np.float64]:
    # A_true[i, k] = P(s_i=1 | h_1=k%2, h_2=k//2)
    pref = (np.arange(n_channels) >= n_channels // 2).astype(int)
    A = np.empty((n_channels, 4))
    for k in range(4):
        h_1, h_2 = index_to_config(k)
        A[:, h_1 + 2 * h_2] = (
            a * np.where(pref == 0, h_1, h_2)
            + (1 - a) * np.where(pref == 0, h_2, h_1)
        )
    return A


def marginal_stats(
    u: NDArray[np.int_],
    s: NDArray[np.int_],
) -> dict[tuple[int, int], dict[str, float]]:
    half = s.shape[1] // 2
    result: dict[tuple[int, int], dict[str, float]] = {}
    for cond in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        mask = (u[:, 0] == cond[0]) & (u[:, 1] == cond[1])
        if mask.any():
            result[cond] = {
                "half1": float(s[mask, :half].mean()),
                "half2": float(s[mask, half:].mean()),
            }
        else:
            result[cond] = {"half1": float("nan"), "half2": float("nan")}
    return result
