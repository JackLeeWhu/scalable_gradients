# 7.3 Motion capture forecasting

We used the CMU subject 35 walking sequences to forecast 297 frames from three observations. The [results section](../RESULTS.md#4-cmu-motion-forecasting-section-73) compares the reported Table 2 result with our reproduction and diagnostics. The [audit](MOCAP_AUDIT.md) explains the gap in detail.

- [Corrected model with learned observation variance](outputs/mocap_diagnostics/corrected_logvar_full300/mocap_prediction_posterior.png)
- [Fixed-variance curriculum forecast](outputs/mocap_diagnostics/window_curriculum_fixedstd1_200/mocap_prediction_posterior.png)
- [Prior fitting diagnostic](outputs/mocap_diagnostics/window_curriculum_fixedstd1_distilled_prior/prior_distillation_tradeoff.png) and [simple forecast baselines](outputs/mocap_protocol_baselines.json)

The published Table 2 MSE of 4.03 remains unmatched. The improved local scores belong to the training extensions.

## Data

Download the ODE2VAE authors' preprocessed [mocap35.mat](https://drive.google.com/file/d/1adqzHEXaGDVObSKbJgT5HBdoZkeMZ8S3/view) and place it at `chapter7/7.3/data/mocap35.mat`. It contains 16 training, 3 validation, and 4 test sequences, each with 300 frames and 50 coordinates. The [data manifest](../7.2/outputs/data_manifest.json) records the SHA-256.

## Evaluate the supplied checkpoints

From this directory, after installing the [Chapter 7 dependencies](../requirements.txt):

```bash
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/corrected_logvar_full300 --samples 50 --drift posterior
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/window_curriculum_logvar_full300 --samples 50 --drift posterior
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/window_curriculum_fixedstd1_200 --samples 50 --drift posterior
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/window_curriculum_fixedstd1_distilled_prior --samples 50 --drift prior
```

## Train and reproduce the diagnostics

Run from this same directory. The conventional full-length runs select a checkpoint on validation MSE and evaluate the remaining 297 frames. The curriculum runs can select checkpoints trained on shorter windows.

```bash
python3 train_mocap_latent_sde.py --frames 300 --iterations 400 --dt 0.02 --eval-samples 50 --adjoint --device cpu --output-dir outputs/mocap_full_400
python3 evaluate_mocap_checkpoint.py --output-dir outputs/mocap_full_400 --samples 50 --drift posterior
python3 diagnose_mocap.py --name corrected_logvar_full300 --frames 300 --iterations 400 --q-logvar --observation-logvar --vectorized-diffusion --adjoint --evaluation-samples 50
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/corrected_logvar_full300 --samples 50 --drift posterior
python3 inspect_mocap_likelihood.py outputs/mocap_diagnostics/corrected_logvar_full300 --diagnostic
python3 diagnose_mocap.py --name fixedstd1_full300 --frames 300 --iterations 400 --q-logvar --fixed-observation-std 1 --adjoint --evaluation-samples 50
python3 diagnose_mocap.py --name fixedstd1_no_time_full300 --frames 300 --iterations 400 --q-logvar --fixed-observation-std 1 --no-time-input --adjoint --evaluation-samples 50
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/fixedstd1_full300 --samples 50 --drift posterior
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/fixedstd1_no_time_full300 --samples 50 --drift posterior
python3 diagnose_mocap.py --name window_curriculum_logvar_full300 --frames 300 --iterations 400 --q-logvar --observation-logvar --variance-warmup-iterations 200 --curriculum-start-frames 30 --curriculum-full-at 300 --random-window-starts --time-scale 30 --vectorized-diffusion --adjoint --evaluation-samples 50
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/window_curriculum_logvar_full300 --samples 50 --drift posterior
python3 diagnose_mocap.py --name window_curriculum_fixedstd1_200 --frames 300 --iterations 200 --q-logvar --fixed-observation-std 1 --curriculum-start-frames 30 --curriculum-full-at 300 --random-window-starts --time-scale 30 --vectorized-diffusion --adjoint --evaluation-samples 50
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/window_curriculum_fixedstd1_200 --samples 50 --drift posterior
python3 distill_mocap_prior.py outputs/mocap_diagnostics/window_curriculum_fixedstd1_200 --name window_curriculum_fixedstd1_distilled_prior --teacher-samples 16 --iterations 1500 --batch-size 4096 --validation-samples 5
python3 evaluate_mocap_diagnostic.py outputs/mocap_diagnostics/window_curriculum_fixedstd1_distilled_prior --samples 50 --drift prior
python3 render_mocap_prior_distillation.py
python3 mocap_protocol_baselines.py
python3 mocap_decoder_capacity_probe.py
```

[Chapter 7 overview](../README.md)
