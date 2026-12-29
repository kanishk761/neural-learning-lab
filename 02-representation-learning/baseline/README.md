[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# How much detail fits in 32 numbers?

Before asking what a latent coordinate means, establish how accurately a compact model can reconstruct the full alphabet and digits.

## Setup

Train a 784 → 128 → 32 → 128 → 784 autoencoder on 125,000 EMNIST ByClass examples from 62 classes. Use seed 42, Adam, pixel binary cross-entropy and 16 epochs. Score held-out pixel mean squared error (MSE) on intensities in [0, 1].

## Results

Test MSE fell from 0.24001 at initialization to 0.008440. The saved examples show which stroke details survive the bottleneck.

![Held-out handwritten inputs and their reconstructions](emnist_reconstructions.png)

## Limitations

An average over pixels can obscure errors in thin strokes. Blank background contributes to the metric.

## Next experiment

Check stroke overlap separately for frequent and rare classes before increasing capacity.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 02-representation-learning/baseline
python autoencoder.py "$EMNIST"
```

[autoencoder.py](autoencoder.py) · [training.log](training.log)
