# what is this?

- reproduce the results of [Isomuary & Friston 2018](https://www.nature.com/articles/s41598-018-35221-w)
- running on [thrml](https://github.com/extropic-ai/thrml), a framework for simulating thermodynamic computers, by [extropic](https://extropic.ai/)
- how did I get this idea? mostly from the vibes and going down some [rabbit holes](https://cyber.fund/content/noumenal)

# why did I do it?

- because its cool!
- to see if I could

# results:

# THRML backend

This repo now has a THRML posterior inference backend for the four-state
hidden-source model. The project package name is `vitro-pomdp`, while the
current code is a flat module layout under `src/` (`synthetic`, `inference`,
`free_energy`, `learning`, `thrml_inference`, `thrml_learning`, `real_data`).

What was ported:
- posterior inference `q(h | o, A)` can be sampled with
  `thrml_inference.thrml_posterior`
- `thrml_learning.train_thrml` mirrors the existing sequential learning loop
  while using THRML posterior samples

What intentionally remains NumPy:
- synthetic data generation
- the Dirichlet/Hebbian update of `A`
- free-energy evaluation
- the analytic posterior in `inference.posterior`

This is intentional: the NumPy posterior is the analytic reference backend,
and the first THRML milestone is correctness against that reference rather
than speed. The model is tiny, so THRML is not expected to be faster here.
Sampling also introduces Monte Carlo error, so posterior and learning results
are compared with tolerances rather than bit-for-bit equality.

Run tests:

```bash
uv run pytest -q
```

Run the backend validation demo:

```bash
uv run python scripts/compare_thrml_backend.py
```

The demo prints posterior KL/error metrics, compares final learned `A`
matrices, and saves `figures/thrml_backend_validation.png`.

Current limitations:
- the model is small, so THRML is a validation backend rather than a speed win
- THRML estimates have Monte Carlo noise
- real spike counts `x1..x64` are not direct generative-model inputs; they are
  loaded separately for later neural-response decoding work

# LLM use

- did I vibe code this?
- yes - in the interest of time I went into a week-long claude code / codex psychosis and am only starting to reintegrate with reality
- however, I am actively working on understanding and improving it, so stay tuned for updates, depending on when this is reviewed!
