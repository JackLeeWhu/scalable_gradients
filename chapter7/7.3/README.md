# 7.3 · Motion-capture forecasting

## Question and design

How well can a latent SDE forecast a walk when it sees only the first three frames? Each sequence has 300 frames and 50 observed coordinates. The model encodes frames **0–2** and forecasts frames **3–299**. We select checkpoints on validation sequences and report test MSE over the 297 future frames, 50 coordinates, four test sequences, and 50 Monte Carlo draws. The paper's Table 2 score is **4.03 ± 0.20**. [Paper §7.3 and Table 2](https://proceedings.mlr.press/v108/li20i/li20i.pdf) · [Supplement §§9.15–9.16](https://proceedings.mlr.press/v108/li20i/li20i-supp.pdf)

Both local forecast modes infer their initial latent state from the same three input frames. The **posterior-drift** forecast keeps using the context encoded from those frames. The **prior-drift** forecast evolves from that initial state with the learned prior drift. Comparing them tests how well the prior can carry the forecast forward once the starting state has been estimated.

## Read the experiments in this order

| Step | Question | What we found |
|---|---|---|
| 1. Establish a reference run | Does the full-length implementation match Table 2? | The initial run scored **32.691** test MSE. The corrected learned-variance implementation scored **33.649**, close to the **33.675** zero-forecast baseline. [Corrected forecast](outputs/mocap_diagnostics/corrected_logvar_full300/mocap_prediction_posterior.png) |
| 2. Diagnose the baseline | Is the model learning a useful forecast mean when it is free to enlarge its observation variance? | Capping or fixing the standard deviation improved the short, 47-future-frame diagnostic. Fixed-variance full-length runs improved on the corrected baseline as well. [Short-run ablation](outputs/mocap_diagnostics/mocap_ablation_50.png) · [Detailed diagnosis](MOCAP_AUDIT.md#controlled-diagnosis) |
| 3. Test a training extension | Can training on windows starting at different points in a walk improve the long forecast? | The learned-variance curriculum scored **20.471** posterior test MSE. The fixed-variance curriculum scored **11.002**. Validation selected both checkpoints during the shorter-window stage. [Fixed-variance curriculum forecast](outputs/mocap_diagnostics/window_curriculum_fixedstd1_200/mocap_prediction_posterior.png) |
| 4. Test the learned prior | Does the same model forecast as well when we switch the drift used for rollout? | The fixed-variance curriculum model scored **146.535** with prior drift. Fitting the prior drift separately reduced its test MSE to **14.000**. [Prior fitting and validation](outputs/mocap_diagnostics/window_curriculum_fixedstd1_distilled_prior/prior_distillation_tradeoff.png) · [Prior forecast](outputs/mocap_diagnostics/window_curriculum_fixedstd1_distilled_prior/mocap_prediction_prior.png) |

In the forecast plots, gray marks the three input frames, the solid line shows the observed walk, and the dashed line shows the forecast mean across draws. The three panels show selected coordinates from one test walk. The MSE in the title summarizes the full test forecast. The [error-by-frame plot](outputs/mocap_diagnostics/window_curriculum_fixedstd1_200/mocap_error_by_frame_posterior.png) shows how error changes across all 297 forecast frames.

**Takeaway.** We reproduced the data split and forecast procedure. The short ablation, training curriculum, and separate prior fit help explain and reduce the local forecast error. The published MSE of **4.03** remains unmatched. Scores from the changed training procedures are reported as extensions. [Numerical results](../RESULTS.md#4-cmu-motion-forecasting-section-73) · [Motion-capture audit](MOCAP_AUDIT.md)

## Data

Download the ODE2VAE authors' preprocessed [mocap35.mat](https://drive.google.com/file/d/1adqzHEXaGDVObSKbJgT5HBdoZkeMZ8S3/view) and place it at `chapter7/7.3/data/mocap35.mat`. The file contains **16 training, 3 validation, and 4 test sequences**. The [data manifest](../7.2/outputs/data_manifest.json) records the SHA-256.

## Evaluate the supplied checkpoints

From this directory, after installing the [Chapter 7 dependencies](../requirements.txt):

```bash
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/corrected_logvar_full300 --samples 50 --drift posterior
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/window_curriculum_logvar_full300 --samples 50 --drift posterior
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/window_curriculum_fixedstd1_200 --samples 50 --drift posterior
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/window_curriculum_fixedstd1_200 --samples 50 --drift prior
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/window_curriculum_fixedstd1_distilled_prior --samples 50 --drift prior
```

## Train and reproduce the diagnostics

Run these commands from the same directory. The baseline and full-length diagnostics select a checkpoint on validation MSE. The curriculum and separate prior fit also select checkpoints on validation data.

### 1. Train the baseline and inspect the likelihood

```bash
python3 train_mocap_latent_sde.py --frames 300 --iterations 400 --dt 0.02 --eval-samples 50 --adjoint --device cpu --output-dir outputs/mocap_full_400
python3 evaluate_mocap_checkpoint.py --output-dir outputs/mocap_full_400 --samples 50 --drift posterior
python3 diagnose_mocap.py --name corrected_logvar_full300 --frames 300 --iterations 400 --q-logvar --observation-logvar --vectorized-diffusion --adjoint --evaluation-samples 50
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/corrected_logvar_full300 --samples 50 --drift posterior
python3 inspect_mocap_likelihood.py outputs/mocap_diagnostics/corrected_logvar_full300 --diagnostic
```

### 2. Compare full-length fixed-variance models

The short-run ablation can be redrawn from the committed run reports with `python3 plot_mocap_ablation.py`.

```bash
python3 diagnose_mocap.py --name fixedstd1_full300 --frames 300 --iterations 400 --q-logvar --fixed-observation-std 1 --adjoint --evaluation-samples 50
python3 diagnose_mocap.py --name fixedstd1_no_time_full300 --frames 300 --iterations 400 --q-logvar --fixed-observation-std 1 --no-time-input --adjoint --evaluation-samples 50
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/fixedstd1_full300 --samples 50 --drift posterior
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/fixedstd1_no_time_full300 --samples 50 --drift posterior
```

### 3. Train with random-start windows

```bash
python3 diagnose_mocap.py --name window_curriculum_logvar_full300 --frames 300 --iterations 400 --q-logvar --observation-logvar --variance-warmup-iterations 200 --curriculum-start-frames 30 --curriculum-full-at 300 --random-window-starts --time-scale 30 --vectorized-diffusion --adjoint --evaluation-samples 50
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/window_curriculum_logvar_full300 --samples 50 --drift posterior
python3 diagnose_mocap.py --name window_curriculum_fixedstd1_200 --frames 300 --iterations 200 --q-logvar --fixed-observation-std 1 --curriculum-start-frames 30 --curriculum-full-at 300 --random-window-starts --time-scale 30 --vectorized-diffusion --adjoint --evaluation-samples 50
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/window_curriculum_fixedstd1_200 --samples 50 --drift posterior
```

### 4. Fit and evaluate the prior drift separately

Use the fixed-variance curriculum checkpoint from Step 3. Evaluate it with prior drift first so the improvement can be measured on the same test protocol.

```bash
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/window_curriculum_fixedstd1_200 --samples 50 --drift prior
python3 distill_mocap_prior.py outputs/mocap_diagnostics/window_curriculum_fixedstd1_200 --name window_curriculum_fixedstd1_distilled_prior --teacher-samples 16 --iterations 1500 --batch-size 4096 --validation-samples 5
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/window_curriculum_fixedstd1_distilled_prior --samples 50 --drift prior
python3 render_mocap_prior_distillation.py
```

The forecast baselines and per-frame decoder probe can run independently of those training stages.

```bash
python3 mocap_protocol_baselines.py
python3 mocap_decoder_capacity_probe.py
```

[Chapter 7 overview](../README.md)
