# 7.2 Synthetic latent SDEs

We trained latent SDEs with stochastic adjoint gradients on newly generated GBM and stochastic Lorenz data. The plots show reconstruction from observed sequences and new trajectories sampled from the learned prior.

- [GBM reconstruction and prior samples](outputs/latent_gbm_figure.png)
- [Lorenz reconstruction and prior samples](outputs/lorenz_context1/latent_lorenz_figure.png)
- [Extended Lorenz figure](outputs/lorenz_context1/latent_lorenz_extended_figure.png) and [terminal mode diagnostic](outputs/lorenz_context1/lorenz_mode_check.png)

The [results section](../RESULTS.md#3-synthetic-latent-sdes-section-72) records the reconstruction scores on training trajectories and the incomplete coverage of one Lorenz mode. The [data manifest](outputs/data_manifest.json) records the generation settings and the [combined preview](outputs/dataset_preview.png) also shows one motion capture sequence from Section 7.3.

## Run

From this directory, after installing the [Chapter 7 dependencies](../requirements.txt):

```bash
python3 generate_data.py --synthetic-only

python3 train_synthetic_latent_sde.py gbm --iterations 300 --batch-size 64 --adjoint --device cpu
python3 render_gbm_figure.py
python3 evaluate_synthetic.py gbm

mkdir -p outputs/lorenz_context1
cp outputs/lorenz_1024.npz outputs/lorenz_context1/lorenz_1024.npz
python3 train_synthetic_latent_sde.py lorenz --iterations 300 --batch-size 64 --context-dim 1 --adjoint --device cpu --output-dir outputs/lorenz_context1
python3 render_extended_lorenz.py --output-dir outputs/lorenz_context1
python3 evaluate_synthetic.py lorenz --output-dir outputs/lorenz_context1
python3 lorenz_mode_check.py
```

The generated arrays and synthetic checkpoints are kept locally. `render_extended_lorenz.py`
redraws both Lorenz figures from the saved checkpoint with fixed sampling seeds. To regenerate the combined preview and manifest as well, prepare the [Section 7.3 data](../7.3/README.md#data) and run the generator without the flag.

[Chapter 7 overview](../README.md)
