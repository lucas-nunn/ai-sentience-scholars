import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from learning import train
from synthetic import generate_us, true_likelihood
from thrml_learning import train_thrml


def test_thrml_learning_tracks_analytic_learning():
    # Keep this short enough for the normal unit suite. With one free hidden
    # block, every THRML Gibbs update is already an exact conditional draw, so
    # warmup is unnecessary for this backend-agreement check.
    _, s = generate_us(32, a=0.75, seed=10)
    o_stream = s.astype(float)
    analytic = train(o_stream, seed=11)
    thrml = train_thrml(
        o_stream,
        n_warmup=0,
        n_samples=100,
        steps_per_sample=1,
        seed=11,
    )

    A_analytic = analytic["A_history"][-1]
    A_thrml = thrml["A_history"][-1]
    A_true = true_likelihood(a=0.75)

    rel_backend = np.linalg.norm(A_thrml - A_analytic, "fro") / np.linalg.norm(A_analytic, "fro")
    rel_analytic_true = np.linalg.norm(A_analytic - A_true, "fro") / np.linalg.norm(A_true, "fro")
    rel_thrml_true = np.linalg.norm(A_thrml - A_true, "fro") / np.linalg.norm(A_true, "fro")

    assert rel_backend < 0.15, (
        f"THRML vs analytic relative error {rel_backend:.4f} >= 0.15; "
        f"analytic vs true {rel_analytic_true:.4f}, THRML vs true {rel_thrml_true:.4f}"
    )
