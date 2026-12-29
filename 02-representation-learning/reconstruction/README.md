[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# When does a VAE reconstruct more accurately?

Compare deterministic reconstruction, decoding a posterior mean and decoding a random draw. Sampling can change the answer.

## Setup

Match data, 128-unit hidden layers, 16 epochs and six widths across the five-character runs. Average squared errors from ten independent draws per test image for the sampled column.

## Results

The ordering reverses between one and 32 dimensions.

| Width | AE | VAE mean | VAE sample |
| --- | ---: | ---: | ---: |
| 1 | .05391 | .04874 | .04895 |
| 32 | .00629 | .00877 | .01260 |

At width 1, the VAE mean had lower error on about 71% of test images. The aggregate hides differences between characters.

![AE and VAE reconstruction differences across latent widths](emnist_reconstruction_quality.png)

![Examples of blur under reconstruction](vae_blur.png)

## Limitations

Initial weights, shuffling and stochastic objectives differ. A single run per width cannot isolate the KL effect.

## Next experiment

Pair random streams across model variants and sweep the KL coefficient. Score stroke overlap alongside pixel error.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 02-representation-learning/reconstruction
# Run global-vs-local first
(cd 32-2312 && python train.py "$EMNIST" 32 2312)
python rescore.py "$EMNIST"
# Compare results_1.csv with reconstruction.csv
```

[reconstruction.csv](reconstruction.csv) · [rescore.py](rescore.py) · [score.py](score.py)
