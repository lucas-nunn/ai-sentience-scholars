from __future__ import annotations

import sys
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt

sys.path.insert(0, str(ROOT / "src"))

from learning import train
from synthetic import generate_us, true_likelihood
from thrml_inference import compare_thrml_to_analytic
from thrml_learning import train_thrml


def _relative_frobenius(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b, "fro") / np.linalg.norm(b, "fro"))


def main() -> None:
    A_true = true_likelihood(a=0.75)
    _, s_batch = generate_us(100, a=0.75, seed=0)
    posterior_cmp = compare_thrml_to_analytic(s_batch.astype(float), A_true, seed=0)

    _, s_stream = generate_us(64, a=0.75, seed=1)
    o_stream = s_stream.astype(float)
    analytic = train(o_stream, seed=2)
    thrml = train_thrml(
        o_stream,
        n_warmup=0,
        n_samples=200,
        steps_per_sample=1,
        seed=2,
    )

    A_analytic = analytic["A_history"][-1]
    A_thrml = thrml["A_history"][-1]
    backend_error = _relative_frobenius(A_thrml, A_analytic)
    analytic_true_error = _relative_frobenius(A_analytic, A_true)
    thrml_true_error = _relative_frobenius(A_thrml, A_true)

    print(f"posterior mean KL: {posterior_cmp['mean_kl']:.6f}")
    print(f"posterior max KL: {posterior_cmp['max_kl']:.6f}")
    print(f"final A analytic vs THRML relative error: {backend_error:.6f}")
    print(f"final A analytic vs A_true relative error: {analytic_true_error:.6f}")
    print(f"final A THRML vs A_true relative error: {thrml_true_error:.6f}")

    q_analytic = np.asarray(posterior_cmp["q_analytic"]).reshape(-1)
    q_thrml = np.asarray(posterior_cmp["q_thrml"]).reshape(-1)

    figures_dir = ROOT / "figures"
    figures_dir.mkdir(exist_ok=True)
    fig_path = figures_dir / "thrml_backend_validation.png"

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(q_analytic, q_thrml, s=18, alpha=0.65, edgecolor="none")
    ax.plot([0, 1], [0, 1], color="black", linewidth=1)
    ax.set_xlabel("analytic posterior probability")
    ax.set_ylabel("THRML posterior probability")
    ax.set_title("THRML backend posterior validation")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)
    print(f"saved figure: {fig_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
