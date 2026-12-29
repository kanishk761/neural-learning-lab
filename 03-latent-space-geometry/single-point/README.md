[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# Why does a decoder trained at one point show patterns elsewhere?

This control isolates what a decoder can draw when every training target is paired with exactly the same latent input.

## Setup

Use (0.5, 0.5) for all 38,374 EMNIST training ones. Fit a 2 → 128 ReLU → 784 sigmoid decoder for 16 epochs, seeds 42, 606 and 919. With binary cross-entropy at a common input, each pixel is optimized at its empirical mean. Probe other coordinates after fitting.

## Results

At the training coordinate the average test MSE was 0.032184, close to 0.032178 for the training mean image. MSE relative to that mean rose from 0.00000579 at the trained point to 0.20424 at (−0.5, −0.5). Zeroing outgoing weights of initially inactive units lowered the latter to 0.18031.

![Outputs around the only trained coordinate](emnist_one_point.png)

![Off-point structure under fixed inputs](emnist_diagonal_patterns.png)

## Limitations

The objective directly constrains only one point. Off-point structure can arise from the decoder architecture and initialization. The ablation accounts for only part of the difference.

## Next experiment

Match initial weights across activation functions and map where units switch on as distance from the training coordinate increases.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 03-latent-space-geometry/single-point
python train.py "$EMNIST"
python probe.py
python plot.py
```

[scores.csv](scores.csv) · [probes.csv](probes.csv) · [train.py](train.py) · [probe.py](probe.py)
