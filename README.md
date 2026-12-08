# CSIDB

Research code for *Coarse-state-informed diffusion bridges for dynamical super-resolution of multiscale physical fields*. The same training and sampling code handles Kolmogorov-flow vorticity, sea-surface temperature (SST), and ocean surface velocity.

The bridge moves from a fine reference field `x_0` toward the upsampled coarse field `y` in the forward process. The reverse sampler makes four endpoint predictions to reconstruct a fine field conditioned on `y`. The experiment configurations retain the discrete schedule used in the archived implementation.

## Run the code

Use Python 3.10 or later and install the dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
python -m csidb train --config configs/csidb_kolmogorov.yaml --data-root data --output runs/kolmogorov
python -m csidb infer --config configs/csidb_kolmogorov.yaml --data-root data --checkpoint runs/kolmogorov/step_050000.pt --output runs/kolmogorov_test --limit 1 --members 4
```

| Experiment | Configuration | Channel order |
| --- | --- | --- |
| Kolmogorov-flow vorticity | `configs/csidb_kolmogorov.yaml` | Three consecutive vorticity snapshots |
| Sea-surface temperature | `configs/csidb_sst.yaml` | `thetao` |
| Ocean surface velocity | `configs/csidb_uv.yaml` | `u_eastward`, `v_northward` |

Use `--iterations 1 --batch-size 1` for a short training check and `--device cpu` for CPU execution. Use `--resume` with a training checkpoint from this repository or `--init-weights` to initialize from compatible archived weights.

## Multi-GPU training

This example trains Kolmogorov-flow vorticity on four GPUs on a single Linux node. CSIDB uses PyTorch DistributedDataParallel with NCCL and one process per GPU.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.run \
  --standalone --nproc_per_node=4 -m csidb train \
  --device cuda --config configs/csidb_kolmogorov.yaml \
  --data-root data --output runs/kolmogorov_ddp
```

The YAML `training.batch_size` is the global batch size and must be divisible by the GPU count. The Kolmogorov preset uses 16 samples per update, or 4 per GPU in this example. Use `--batch-size` to set the batch size per GPU and `--microbatch-size` to control how many local samples are processed per forward pass. To use a different number of GPUs, update both `CUDA_VISIBLE_DEVICES` and `--nproc_per_node`.

## Data and checkpoints

Data and checkpoint files are supplied separately. Supply the prepared NumPy arrays and provide a local checkpoint with `--checkpoint` for inference. The YAML files specify the normalization, filenames, and bridge parameters.

- Place the Kolmogorov arrays under `data/kolmogorov/`. Each array has shape `[trajectory, time, height, width]`. The final 10% of trajectories form the held-out split.
- Place the ocean arrays under `data/nwp/datasets/<split>/hr/` and `data/nwp/datasets/<split>/<coarse_product>/`. Each variable is stored in its own `[time, height, width]` array. Place the ocean mask at `data/nwp/static/mask_hr_448.npy`. The SST preset uses `lr_base`, and the velocity preset uses `lr_gauss_prefilter`.
- For inference with a standalone coarse field, pass `--coarse field.npy` in physical units with shape `[channels, height, width]` or `[batch, channels, height, width]`. Use `--mask ocean_mask.npy` to point to the ocean mask.

Inference saves a `field_XXXXX.npz` per sample with the reconstructed ensemble, the coarse field on the target grid, and seeds. When a reference is available, the file also includes the reference and errors of the ensemble mean. The ocean mask determines valid grid cells for error calculation.

## License

The [S-Lab License 1.0](LICENSE) allows source redistribution and use for non-commercial purposes under its terms.
