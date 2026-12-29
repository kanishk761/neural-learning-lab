[Neural Learning Lab](README.md)

# Reproducing the experiments

The root [requirements](requirements.txt) record the Python packages used on Linux with Python 3.12. The numerical experiments use NumPy and CPU execution. Several training scripts use multiprocessing with `fork`. Use Linux for a full replay. Set `MPLBACKEND=Agg` on a headless machine.

Run the [setup and tests](README.md#run-a-first-check) from the repository root. Then use the command block in a study README. Each block begins at the repository root. Use a fresh working copy for retraining because local runs can replace checked-in figures, metrics or weights.

## No dataset download required

| Command from the root | What it checks |
| --- | --- |
| `python shared/snapshots.py decode` | Redraw the two coordinate sweeps using saved decoder weights |
| `python -m unittest discover -s tests -v` | Verify the index, links, source syntax and published metrics. Replay synthetic controls and decoder inference in temporary directories |
| `python 05-latent-transformations/posterior-audit/rotation_audit.py > repeat.csv` | Refit all 18 configurations on digits supplied by scikit-learn |

The glyph traversal and conditional models include learned weights in their Python files. The two small VAE decoders, single-point decoder and diffusion model include weight files. The remaining studies provide training code and summary results. Per-image tables, input arrays, intermediate codes, noise trajectories and full training datasets stay local. Small illustrative samples appear in static figures.

## Full replay order

[Prepare EMNIST](datasets/README.md) and export an absolute `EMNIST` path. Read each chain from left to right. Independent studies can run directly. The [path index](shared/paths.json) maps short names to folders.

| Goal | Run in order |
| --- | --- |
| Matched AE and VAE metrics | [Bottleneck sweep](02-representation-learning/bottleneck-sweep/) → [Class diversity](02-representation-learning/class-diversity/) → [Geometry](03-latent-space-geometry/global-vs-local/) → [Reconstruction](02-representation-learning/reconstruction/) |
| Interpolation | [Rotation transfer](05-latent-transformations/rotation-transfer/) → [Continuous rotation](05-latent-transformations/continuous-rotation/) |
| Cluster movement or stroke changes | [Decoder warm-up](06-learning-dynamics/decoder-warmup/) → [Trajectories](06-learning-dynamics/training-trajectories/) or [Stroke interventions](06-learning-dynamics/stroke-interventions/) |
| Random input comparison | [Frozen encoder](06-learning-dynamics/frozen-encoder/) → [Random input](03-latent-space-geometry/random-input/) |

The standard five-character task uses EMNIST ByClass IDs 0, 1, 2, 8 and 24 (uppercase O). It contains 27,766 test examples. The 2D posterior illustration uses a smaller balanced training set. The rotation and family studies use different class lists. Split details live with each experiment.

## What was checked

- The rotation audit, shortcut diagnostic and both synthetic efficiency tasks were rerun against the recorded results. The audit reports six configuration averages alongside 18 individual runs. Timing fields vary.
- Reconstruction, geometry, rotation transfer and continuous interpolation were checked using locally available checkpoints or saved codes. The six conditional and shared models were rescored on synthetic or local handwriting examples as applicable.
- The single-point decoder, random-input and frozen-encoder controls were checked on digit 1. The trajectory summaries came from saved seed-42 snapshots. The denoising comparison used the same trained weights for every sampler.

Only selected training runs were repeated end to end. Numerical differences can arise across BLAS libraries and platforms, especially after many updates. Compare aggregate metrics and seed ranges. A seed sweep on one split estimates variation across fits, with no independent estimate of variation across datasets.
