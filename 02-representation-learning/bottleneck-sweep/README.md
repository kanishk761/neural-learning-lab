[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# What breaks as the bottleneck shrinks?

A recognizable reconstruction at one dimension can hide substantial error. A sweep shows the price of that compression.

## Setup

Fit separate autoencoders at six widths on the same 125,000 training examples from all 62 classes. Keep the two 128-unit hidden layers and the training schedule fixed. Score the same test split.

## Results

At one dimension, pixel MSE was 8.26 times the 32-dimensional baseline.

| Dimensions | 32 | 16 | 8 | 4 | 2 | 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MSE | .00844 | .01707 | .02836 | .04373 | .05690 | .06968 |

![Reconstruction quality at six bottleneck widths](emnist_latent_sweep.png)

## Limitations

Each width has a single fit. The comparison changes the number of parameters slightly and does not measure bit rate.

## Next experiment

Repeat with multiple seeds and compare reconstruction against a linear bottleneck at each width.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 02-representation-learning/bottleneck-sweep
for d in 32 16 8 4 2 1; do python autoencoder.py "$EMNIST" "$d"; done
python compare.py "$EMNIST"
```

[metrics.csv](metrics.csv) · [autoencoder.py](autoencoder.py) · [compare.py](compare.py)
