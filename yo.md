# Vitro POMDP

A light reviewer-facing pass through the model is in `notebooks/08_final_review.ipynb`.

## Synthetic

The synthetic section constructs the four-state hidden-source stream and its 32-channel likelihood matrix from a known `a=0.75` generative process.

![Synthetic figure](figures/final_synthetic.png)

The figure pairs the true likelihood structure with an observed binary stream, empirical source marginals, and balanced hidden-state counts.

## Free energy

The free energy section verifies the variational objective by moving from a uniform posterior to the exact posterior and checking the negative-log-evidence bound.

![Free energy figure](figures/final_free_energy.png)

The figure shows the free-energy path closing onto evidence and an information-plane view of accuracy, complexity, and total free energy.

## Inference

The inference section applies the analytic posterior to held-out synthetic observations under the known likelihood matrix.

![Inference figure](figures/final_inference.png)

The figure shows posterior trajectories with the true hidden config overlaid and the distribution of posterior mass assigned to the true config.

## THRML inference

The THRML inference section samples the same posterior and checks it against the analytic NumPy reference.

![THRML inference figure](figures/final_thrml_inference.png)

The figure shows analytic-vs-THRML posterior agreement and the per-config Monte Carlo error over the comparison batch.

## Learning

The learning section trains the sequential Dirichlet model on the generated stream and evaluates the learned likelihood on held-out observations.

![Learning figure](figures/final_learning.png)

The figure shows recovered likelihood structure, convergence of `A`, and held-out posterior mass after training.
