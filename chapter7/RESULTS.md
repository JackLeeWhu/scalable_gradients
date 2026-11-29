# Reproduction results for Sections 5 and 7

**Jingxiang Xu.** Independent study of [Li et al. (2020)](https://proceedings.mlr.press/v108/li20i.html) and its [supplement](https://proceedings.mlr.press/v108/li20i/li20i-supp.pdf). The [Chapter 7 guide](README.md) introduces the questions and gives the reading order for the figures. This page records the evidence and the scope of each conclusion.

## 1. Model and experimental scope

Section 5 introduces a latent SDE with a prior drift, a data-conditioned posterior drift, and a shared diffusion. Under the regularity assumptions in Supplementary Sections 9.9–9.10, the negative evidence lower bound is the expected observation negative log-likelihood plus the initial-state KL and a pathwise KL. For diagonal diffusion, the latter is the expected time integral of half the squared norm of the coordinatewise drift difference scaled by the corresponding diffusion coefficient. Sharing the diffusion is essential for this expression. In our code, `torchsde.sdeint_adjoint(..., logqp=True)` integrates the posterior path, estimates its pathwise KL contribution, and computes gradients with the stochastic adjoint. Figure 3 is a model diagram, not a separate numerical experiment.

The experiments progress from analytic gradient checks (7.1), to observed-path reconstruction and unconditional generation (7.2), to forecasting real motion from three input frames (7.3). We use independent draws and locally trained weights. The supplement specifies much of the setup, and each section documents our choices where the specifications leave room for interpretation.

The stochastic-adjoint argument in Section 3 and Supplementary Sections 9.1–9.8 has a narrower scope than a generic instruction to "run an SDE backwards." Theorem 2.1 supplies a smooth inverse *Stratonovich* flow; Lemma 3.1 differentiates that inverse flow for a fixed terminal state. Theorem 3.2 then composes the backward calculation with the **random terminal state produced by the forward solve**, using an Itô map rather than assuming that state is adapted to the backward filtration. Theorem 3.3 requires both pointwise solver convergence and local uniform convergence in the terminal state; Supplementary Section 9.7 establishes the latter for one-dimensional Euler–Maruyama. Supplementary Section 9.8 explains why a diagonal-noise original SDE still permits a commutative-noise Milstein adjoint. Our experiments test numerical consequences of this framework through TorchSDE; they do not constitute independent proofs or a new implementation of the backward SDE.

## 2. Numerical gradients (Section 7.1)

### Fixed-step accuracy against an analytic gradient

For Supplementary Example 2, we compare direct differentiation through a Milstein solver and a Milstein stochastic adjoint against an analytic gradient. Each setting uses 10 parameters, 16 trajectories per draw, and 64 independent Brownian seeds. Both methods use the same paths within each comparison.

| Milstein steps | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|
| Direct backpropagation, median gradient MSE | 4.08×10⁻⁵ | 1.04×10⁻⁵ | 2.60×10⁻⁶ | 5.67×10⁻⁷ |
| Stochastic adjoint, median gradient MSE | 1.89×10⁻⁶ | 4.27×10⁻⁷ | 1.19×10⁻⁷ | 2.50×10⁻⁸ |

Both error curves decrease as the step size shrinks. [Fixed-step figure](7.1/outputs/numerical_study.png) · [CSV](7.1/outputs/numerical_study.csv) · [Summary](7.1/outputs/numerical_study_summary.json)

### Work and runtime at the tested settings

Adaptive SRK forward integration with an adaptive Milstein adjoint gives median total forward-plus-backward function evaluations of **494, 1,033, and 3,898** at absolute tolerances 10⁻², 10⁻³, and 10⁻⁴, respectively. The corresponding median gradient RMSE values are **0.00123, 0.000285, and 0.0000618**. On this CPU and short test problem, the median time/error pairs were Euler backpropagation (256 steps) **0.084 s / 0.00491**, Milstein backpropagation (64 steps) **0.0287 s / 0.00138**, and Milstein adjoint (64 steps) **0.120 s / 0.000284**. The configurations use different numbers of solver steps. The time and error pairs describe the performance of each configuration on the local CPU and this short test problem.

[Adaptive result](7.1/outputs/adaptive_study.png) · [CPU result](7.1/outputs/efficiency_study.png)

### Solver graph retained for backward

With the same 10-parameter SDE, 64 trajectories, two output times, and Milstein solves, we used PyTorch saved-tensor hooks to count the tensor payload retained for backward after the forward solve. At **16 to 512 steps**, direct backpropagation grew from **1.39 to 45.14 MiB** and from **371 to 11,779 graph nodes**. The adjoint retained **0.0099 MiB and 2 graph nodes** throughout. Three independent Brownian seeds gave the same graph sizes. This directly checks the graph-retention mechanism behind the paper's scalable-gradient claim. The measurement is limited to the retained tensors and graph. The paper's reported memory reduction covers a broader scope that includes other allocations. [Graph figure](7.1/outputs/graph_memory_study.png) · [raw measurements](7.1/outputs/graph_memory_study.csv) · [settings and medians](7.1/outputs/graph_memory_study_summary.json). The [TorchSDE documentation](https://github.com/google-research/torchsde/blob/master/DOCUMENTATION.md) distinguishes direct solver backpropagation from adjoint integration.

### Additional analytic examples and formula choices

Applying Itô's formula to the stated exact solution of Supplementary Example 2 gives the drift `−p² sin(x) cos³(x)`. We use this expression to keep the numerical and analytic calculations consistent. Example 1 also swaps the roles of its two parameters between the printed SDE and exact solution. Our six-panel study uses the exact solution of the printed SDE. The six-panel comparison records our losses, random draws, and solver options. [Supplementary results](7.1/outputs/supplement_figure7_style.png) · [Measurements](7.1/outputs/supplement_examples_1_3.csv)

## 3. Synthetic latent SDEs (Section 7.2)

We generated 1,024 GBM paths on 51 observation times and 1,024 stochastic Lorenz paths on 41 times, following the supplement's parameters and adding observation noise with standard deviation 0.01. Lorenz uses an Euler–Maruyama internal step of 0.005 because the paper does not state its generation step. Models have four-dimensional latent states, a reverse GRU encoder, 100-unit single-hidden-layer drift/diffusion networks, and a linear decoder. We used a one-dimensional encoder context, Adam with initial learning rate 0.01 and 0.999 per-step decay, stochastic adjoint differentiation, a 0.01 training solver step, 300 iterations, batch size 64, and a 50-iteration linear KL warmup. Batch size and iteration count are implementation choices because the paper does not report them.

### Posterior reconstruction on training paths

The GBM [reconstruction and prior figure](7.2/outputs/latent_gbm_figure.png) includes a 95% posterior band from 512 samples. The Lorenz [main figure](7.2/outputs/lorenz_context1/latent_lorenz_figure.png) and [extended figure](7.2/outputs/lorenz_context1/latent_lorenz_extended_figure.png) show new trajectories, reconstructions, and prior samples. Descriptive posterior-mean MSE on **16 training paths** was **0.00121** for GBM and **0.00581** for Lorenz. Both scores describe reconstruction of a subset of the training data.

### Prior generation and Lorenz mode coverage

Figure 5 in the paper highlights a prior that generates both Lorenz modes. We assess this separately from reconstruction. At $t=1$, each of the 1,024 reference paths and 512 prior paths contributes its standardized first observed coordinate. **51.2%** of the reference endpoints and **23.2%** of the prior endpoints have negative $x$. The reference histogram also has sharper peaks near $x=-0.85$ and $x=+0.85$. The sign gives a simple proxy for the side of the attractor, and the histogram also captures the position and spread of the peaks. This is evidence of partial reproduction of the Lorenz prior for the fitted checkpoint. [Paper Figure 5](https://proceedings.mlr.press/v108/li20i/li20i.pdf) · [Endpoint histogram](7.2/outputs/lorenz_context1/lorenz_mode_check.png) · [Endpoint statistics](7.2/outputs/lorenz_context1/lorenz_mode_check.json)

### Lorenz start-to-end analysis

To locate the bias, compare the sign of the decoded $x$ at $t=0$ and $t=1$ for the same paths. The prior sample uses the trained checkpoint and seed 16561 from the histogram script.

| Share with positive $x$ | At $t=0$ | At $t=1$ |
|---|---:|---:|
| Lorenz reference paths | 535 / 1,024 (52.2%) | 500 / 1,024 (48.8%) |
| Learned prior paths | 357 / 512 (69.7%) | 393 / 512 (76.8%) |

Among the prior paths, 122 moved from a negative start to a positive endpoint, and 86 moved in the opposite direction. These counts compare signs at two times. A path may cross zero several times between them. The sample therefore shows an imbalance at initialization and a net increase in the positive share during rollout.

There is also an analytic check on initialization. In the fitted model, the initial latent coordinates are independent Gaussians with means $\mu_j$ and standard deviations $\sigma_j$. If $w_j$ and $b_x$ are the decoder weights and bias for the observed $x$ coordinate, the decoded $x(0)$ is Gaussian with mean $b_x+\sum_j w_j\mu_j$ and variance $\sum_j w_j^2\sigma_j^2$. The saved parameters give mean **0.344**, standard deviation **0.715**, and $P(x(0)>0)=\text{68.5\%}$ to one decimal place. This identifies a right-shifted initial distribution in this checkpoint. Its cause in training and its consistency across training seeds remain open. [Decoder and prior sampler](7.2/train_synthetic_latent_sde.py#L48) · [Start-to-end sample settings](7.2/lorenz_mode_check.py)

## 4. CMU motion forecasting (Section 7.3)

### Evaluation protocol and scores

The ODE2VAE-preprocessed CMU subject 35 data contain **16/3/4 training/validation/test sequences**, each with **300 frames × 50 coordinates**. The encoder receives the first three frames. MSE is evaluated on the remaining 297 frames. Training uses Euler steps of 0.02 (one fifth of the 0.1 observation interval), Adam starting at 0.01 with 0.999 decay, at most 400 iterations, KL weight 0.1 with a 200-iteration warmup, and validation-selected checkpoints. The KL choice, zero initialization of the final drift layers, and gradient clipping are local implementation choices. The authors did not publish the exact selected configuration. Test evaluation uses 50 independent draws from each fixed checkpoint.

| Model | Best validation MSE | Test MSE, 297-frame posterior forecast |
|---|---:|---:|
| Published latent SDE, Table 2 | — | **4.03 ± 0.20** |
| Initial implementation, learned observation variance | 31.27 | **32.691 ± 0.011** |
| Corrected log-variance, learned observation variance | 31.84 | **33.649 ± 0.001** |
| Zero forecast, same local test data | — | **33.675** |
| Diagnostic · fixed observation std = 1, time inputs | 18.77 | **23.258 ± 0.033** |
| Diagnostic: fixed std = 1, no explicit time inputs | 24.93 | **16.335 ± 0.257** |
| Extension · random-start window curriculum, normalized time, and variance warmup | 22.89 | **20.471 ± 0.099** |
| Extension · random-start window curriculum, normalized time, fixed std = 1 | 17.13 | **11.002 ± 0.266** |

The local `±` values are 95% Monte Carlo $t$ half-widths based on 50 prediction draws at a fixed checkpoint and test split. The paper does not fully specify its interval construction. The no-time model has a worse validation score despite a better test score than the time-input model. This reversal illustrates the importance of selecting on validation data.

### Baseline diagnosis

The corrected learnable log-variance model completed 400 iterations on 300-frame sequences with the Figure 10 architecture and 11,845 counted parameters. Its mean forecast stayed near zero and its score remained close to the zero-forecast baseline. Its training reconstruction MSE was **33.78** and its mean observation standard deviation was **3.69**, with a maximum of **20.09**. These results, together with the short-run ablation, support a variance-driven optimization failure in our implementations. [Corrected forecast](7.3/outputs/mocap_diagnostics/corrected_logvar_full300/mocap_prediction_posterior.png) · [Observation-variance diagnosis](7.3/MOCAP_AUDIT.md#controlled-diagnosis)

The fixed-variance runs improved the overall mean forecast but retained substantial late errors. With time inputs, MSE went from **11.38** over frames 3–49 to **35.65** over frames 200–299, and the decoded prediction became nearly constant. Without explicit time inputs, the forecast retained periodic movement, with **21.92** MSE over frames 200–299. [Time-input forecast](7.3/outputs/mocap_diagnostics/fixedstd1_full300/mocap_prediction_posterior.png) · [No-time forecast](7.3/outputs/mocap_diagnostics/fixedstd1_no_time_full300/mocap_prediction_posterior.png)

### Extensions and prior-drift evaluation

The learned-variance curriculum selected iteration **210**, when the training windows were **219 frames** long. The fixed-variance curriculum selected iteration **100**, with **120-frame** windows. Both use the same three input frames and 297-frame test evaluation as the baseline. Their test scores reflect an alternative training procedure and checkpoint selection during the shorter-window stage. [Curriculum forecast](7.3/outputs/mocap_diagnostics/window_curriculum_fixedstd1_200/mocap_prediction_posterior.png) · [Curriculum audit](7.3/MOCAP_AUDIT.md#random-start-window-curriculum)

| Fixed-variance curriculum and prior fitting | Drift used in the forecast | Test MSE |
|---|---|---:|
| Curriculum checkpoint | Posterior | 11.002 ± 0.266 |
| Same curriculum checkpoint | Prior | 146.535 ± 2.353 |
| Prior drift fitted in a separate stage | Prior | 14.000 ± 0.653 |

Both drift evaluations infer the initial state from the first three frames. The teacher-to-prior fitting stage uses training trajectories and selects updates on validation prior-forecast MSE. It changes only the prior drift, reduces estimated training path KL from about **7,372** to **274**, and preserves the posterior reconstruction. The improvement tests prior/posterior alignment as a source of error in our checkpoint. [Prior fitting audit](7.3/MOCAP_AUDIT.md#separate-prior-fitting) · [Fitting tradeoff](7.3/outputs/mocap_diagnostics/window_curriculum_fixedstd1_distilled_prior/prior_distillation_tradeoff.png)

### Independent diagnostic checks

A six-dimensional frame autoencoder with the Figure 10 decoder widths obtained **1.80** validation and **1.26** test reconstruction MSE when it received each target frame. This checks the decoder's ability to represent individual poses. A separate forecast baseline selected on validation uses only the first three input frames. The selected rank-12 PCA autoregression scored **14.45** validation and **15.50** test MSE over 297 frames. The best nearest-start rule scored **17.62** on test. These results show what can be represented and predicted under the local data split, with selection uncertainty given three validation sequences. [Decoder probe](7.3/outputs/mocap_decoder_capacity_probe.json) · [Forecast baselines](7.3/outputs/mocap_protocol_baselines.json)

## Conclusion

The numerical studies show decreasing gradient error with finer steps and a smaller retained graph for the adjoint. The synthetic study shows close training-path reconstructions and partial coverage of the Lorenz modes. The motion-capture study reproduces the evaluation protocol and identifies variance, long-horizon decoding, and learned prior drift as sources of error in the local runs. The published Table 2 score of 4.03 remains unmatched.
