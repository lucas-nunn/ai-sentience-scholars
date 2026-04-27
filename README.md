# Variational Vitro

**what is this?**

- reproduction of the in-silico Bayesian source-separation model from [Isomura & Friston 2018](https://www.nature.com/articles/s41598-018-35221-w)
- with the posterior inference step implemented as a [THRML](https://github.com/extropic-ai/thrml) categorical energy-based sampling program
- the THRML backend recovers the same posterior and learning trajectory as the analytic Bayesian implementation

**implications**

- Isomura and Friston use the free-energy framework to connect Bayesian inference, neural responses, and learning
- the same Bayesian update can be realized not only as analytic variational message passing, but also as sampling from an energy-based factor graph, which is more biologically analogous

![A recovery analytic vs THRML](figures/04_A_recovery_analytic_vs_thrml.png)
**Figure 1.** Analytic and THRML-driven learning recover the likelihood matrix $A$ with nearly identical trajectories. The y-axis shows relative Frobenius error between the current learned matrix $A\_t$ and the true matrix $A\_{\text{true}}$. Replacing the exact analytic posterior with THRML Gibbs sampling preserves the Bayesian learning dynamics.

![Learned A matrix vs true A matrix](figures/03_A_comparison.png)
**Figure 2.** Recovery of the likelihood matrix $A$. The true matrix $A\_{\text{true}}$ defines the probability that each stimulation channel is active under each hidden source configuration. After Bayesian learning, the model recovers the same block structure: source-specific channels, mixed single-source states, and the fully active \((1,1)\) state. The residual plot shows finite-sample estimation error between the learned and true likelihood matrices.

![Free Energy](figures/06_free_energy_history.png)
**Figure 3.** Free energy during synthetic learning under the analytic and THRML posterior backends. The model converges rapidly because the synthetic task is small and correctly specified; after the early drop, instantaneous free energy fluctuates with the difficulty of individual stimulation patterns. The close overlap between analytic and THRML curves shows that the sampling backend preserves the same free-energy behavior.

# Methods

for details, see [full_demo.ipynb](notebooks/full_demo.ipynb)

**task**

- this project implements the Bayesian source-separation "cocktail party" model from Isomura & Friston 2018
- two hidden binary sources, $u_1$ and $u_2$, [generate a 32-bit stimulation pattern](src/synthetic.py) $s$
- the first 16 stimulation channels are mostly driven by $u_1$, while the last 16 are mostly driven by $u_2$
- the model must solve the inverse problem: given the 32-bit stimulation pattern, infer which hidden source state caused it

![channel stimulation probability](figures/01_stimulation_probabilities.png)
**Figure 4.** Synthetic stimulation statistics for the Isomura-style source-separation task. Two binary hidden sources generate a 32-channel stimulation pattern: channels 0–15 are mostly driven by source \(u_1\), while channels 16–31 are mostly driven by source \(u_2\). The four panels show the empirical stimulation probability for each channel conditioned on the true hidden source configuration.

**model**

- since there are two binary sources, there are four hidden states: $(0,0), (0,1), (1,0), (1,1)$
- the relationship between hidden states and stimulation channels is represented by a likelihood matrix $A$, where $A_{ik}$ is the probability that channel $i$ is active under hidden state $k$
- for each stimulation pattern, the model computes $q(h\mid{s}, A)$ [analytically](src/inference.py)
- it uses this posterior belief to update $A$ with a [Dirichlet/Hebbian-style learning rule](src/learning.py)

**THRML posterior**

- the reference implementation computes the posterior analytically
- the THRML backend represents the same posterior as a [small energy-based factor graph](src/thrml_inference.py)
- each stimulation pattern has:
  - one hidden categorical node with four states $(0,0), (0,1), (1,0), (1,1)$
  - 32 observed binary nodes, one for each stimulation channel
  - factors encoding $\log{P(s_i\mid{h}, A)}$
- the 32 stimulation nodes are clamped to the observed pattern as THRML Gibbs-samples the hidden node
- the posterior $q(h\mid{s}, A)$ is estimated by counting how often each hidden state appears in the samples
- this replaces the exact softmax posterior with a sampling-based posterior, while leaving the learning rule unchanged

# Conclusion

_why did I do this?_

- because it is cool, to see if I could, and to learn

_where did the idea come from?_

- it was a high uncertainty weighted average of [two sources](https://arxiv.org/abs/2508.06980) of [inspiration](https://cyber.fund/content/noumenal) running between my mind and Claude

_what will come next?_

- this is a vibe-research POC and I will continue to attempt to deepen my understanding of the material at hand and refine the project accordingly

_was this made using LLMs?_

- yes, in the interest of time I entered a multi-day claude code psychosis and am only starting to reintegrate with reality

_does this make sense?_

- I would like it if someone could tell me

**thank you for reading!**
