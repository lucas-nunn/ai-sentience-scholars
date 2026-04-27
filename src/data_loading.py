from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def load_culture(path: str | Path) -> dict[str, NDArray]:
    """Load one culture's spike CSV into a dict of numpy arrays.

    Returns
    -------
    dict with keys
        'trial' : (n_epochs,) int   — trial index per epoch
        't'     : (n_epochs,) int   — within-trial epoch index
        'u'     : (n_epochs, 2) int — hidden sources [u1, u2]
        's'     : (n_epochs, 32) int — stimulation pattern, binary
        'x'     : (n_epochs, 64) int — spike counts, non-negative
    """
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

    s_cols = [f"s{i}" for i in range(1, 33)]
    x_cols = [f"x{i}" for i in range(1, 65)]
    return {
        "trial": df["trial"].to_numpy(dtype=int),
        "t": df["t"].to_numpy(dtype=int),
        "u": df[["u1", "u2"]].to_numpy(dtype=int),
        "s": df[s_cols].to_numpy(dtype=int),
        "x": df[x_cols].to_numpy(dtype=int),
    }


def validate_culture(culture: dict[str, NDArray]) -> dict:
    """Compute sanity-check metrics on a loaded culture. No asserts; pure."""
    trial, t, u, s, x = culture["trial"], culture["t"], culture["u"], culture["s"], culture["x"]
    n_epochs = trial.shape[0]
    trials = sorted({int(v) for v in trial})

    shape_ok = (
        u.shape == (n_epochs, 2)
        and s.shape == (n_epochs, 32)
        and x.shape == (n_epochs, 64)
        and t.shape == (n_epochs,)
    )

    half = s.shape[1] // 2
    conds = [(0, 0), (0, 1), (1, 0), (1, 1)]
    u_counts: dict[tuple[int, int], int] = {}
    s_marginals_per_u: dict[tuple[int, int], tuple[float, float]] = {}
    x_mean_per_u: dict[tuple[int, int], float] = {}
    for cond in conds:
        mask = (u[:, 0] == cond[0]) & (u[:, 1] == cond[1])
        u_counts[cond] = int(mask.sum())
        if mask.any():
            s_marginals_per_u[cond] = (
                float(s[mask, :half].mean()),
                float(s[mask, half:].mean()),
            )
            x_mean_per_u[cond] = float(x[mask].mean())
        else:
            s_marginals_per_u[cond] = (float("nan"), float("nan"))
            x_mean_per_u[cond] = float("nan")

    return {
        "shape_ok": shape_ok,
        "n_epochs": n_epochs,
        "n_trials": len(trials),
        "trials": trials,
        "u_counts": u_counts,
        "rho_estimate": float(u.mean()),
        "s_marginals_per_u": s_marginals_per_u,
        "x_zero_fraction": float((x == 0).mean()),
        "x_mean_per_u": x_mean_per_u,
        "x_max": int(x.max()),
    }
