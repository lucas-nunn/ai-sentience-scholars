from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from free_energy import free_energy
from inference import posterior
from learning import train
from synthetic import generate_us, true_likelihood
from thrml_inference import compare_thrml_to_analytic, thrml_posterior
from thrml_learning import train_thrml


def _relative_frobenius(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b, "fro") / np.linalg.norm(b, "fro"))


def _relative_frobenius_history(A_history: np.ndarray, A_ref: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(A_ref, "fro")
    return np.array([np.linalg.norm(A_t - A_ref, "fro") / denom for A_t in A_history])


def main() -> None:
    seed = 7
    n_epochs = 64
    A_true = true_likelihood(a=0.75)
    u, o = generate_us(n_epochs, a=0.75, rho=0.5, seed=seed)
    o_stream = o.astype(float)

    q_analytic_direct = posterior(o_stream[:8], A_true)
    q_thrml_direct = thrml_posterior(
        o_stream[:8],
        A_true,
        n_warmup=10,
        n_samples=500,
        seed=seed + 1,
    )
    posterior_cmp = compare_thrml_to_analytic(o_stream[:50], A_true, seed=seed + 2)

    analytic = train(o_stream, seed=seed)
    thrml = train_thrml(
        o_stream,
        n_warmup=0,
        n_samples=200,
        steps_per_sample=1,
        seed=seed,
    )

    analytic_error = _relative_frobenius_history(analytic["A_history"], A_true)
    thrml_error = _relative_frobenius_history(thrml["A_history"], A_true)
    backend_error = _relative_frobenius(thrml["A_history"][-1], analytic["A_history"][-1])

    fe = free_energy(o_stream[0], analytic["q_history"][0], analytic["A_history"][0])

    print(f"u shape: {u.shape}")
    print(f"o shape: {o.shape}")
    print(f"A_true shape: {A_true.shape}")
    print(f"direct posterior shapes: {q_analytic_direct.shape}, {q_thrml_direct.shape}")
    print(f"posterior mean KL: {posterior_cmp['mean_kl']:.6f}")
    print(f"posterior max KL: {posterior_cmp['max_kl']:.6f}")
    print(f"posterior mean absolute error: {posterior_cmp['mean_abs_error']:.6f}")
    print(f"final analytic A vs A_true relative error: {analytic_error[-1]:.6f}")
    print(f"final THRML A vs A_true relative error: {thrml_error[-1]:.6f}")
    print(f"final THRML vs analytic A relative error: {backend_error:.6f}")
    print(
        "free-energy keys: "
        + ", ".join(f"{key}={float(value):.6f}" for key, value in fe.items())
    )


if __name__ == "__main__":
    main()
