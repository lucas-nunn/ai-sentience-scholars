from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


def _numbered_columns(columns: list[str], prefix: str, expected: int) -> list[str]:
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    matches: list[tuple[int, str]] = []
    for col in columns:
        match = pattern.match(col)
        if match:
            matches.append((int(match.group(1)), col))
    matches.sort()
    expected_numbers = list(range(1, expected + 1))
    found_numbers = [num for num, _ in matches]
    if found_numbers != expected_numbers:
        raise ValueError(
            f"expected columns {prefix}1..{prefix}{expected}, "
            f"found numbered suffixes {found_numbers}"
        )
    return [col for _, col in matches]


def _assert_binary(name: str, arr: np.ndarray) -> None:
    if not np.all(np.isin(arr, [0, 1])):
        raise AssertionError(f"{name} must be binary")


def load_isomura_csv(path) -> dict:
    """Load an epoch-level Isomura CSV into model inputs and spike counts.

    The generative model consumes only ``o`` (the s1..s32 stimulation columns).
    Spike counts x1..x64 are returned for later empirical decoding work, not as
    direct model inputs.
    """
    csv_path = Path(path)
    df = pd.read_csv(csv_path)
    df = df.rename(columns=lambda col: str(col).strip())
    df = df.loc[:, [col for col in df.columns if col]]

    columns = list(df.columns)
    if "u1" not in df or "u2" not in df:
        raise ValueError("CSV must contain u1 and u2 columns")

    s_cols = _numbered_columns(columns, "s", 32)
    x_cols = _numbered_columns(columns, "x", 64)

    u = df[["u1", "u2"]].to_numpy(dtype=np.int_)
    o = df[s_cols].to_numpy(dtype=np.int_)
    x = df[x_cols].to_numpy(dtype=np.float64)

    assert u.shape == (len(df), 2)
    assert o.shape == (len(df), 32)
    assert x.shape == (len(df), 64)
    _assert_binary("u", u)
    _assert_binary("o", o)
    if not np.all(np.isfinite(x)):
        raise AssertionError("x must be finite")
    if np.any(x < 0):
        raise AssertionError("x must be nonnegative")

    result = {"u": u, "o": o, "x": x}
    if "trial" in df:
        result["trial"] = df["trial"].to_numpy()
    if "epoch" in df:
        result["epoch"] = df["epoch"].to_numpy()
    elif "t" in df:
        result["epoch"] = df["t"].to_numpy()
    return result
