[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# What do the two means and standard deviations encode?

Plot the uncertainty assigned to an individual example alongside its reconstruction.

## Setup

Use a diagonal Gaussian with two coordinates, seed 2312, 2,000 training examples per class and 30 epochs. Evaluate all 27,766 held-out images of the five characters.

## Results

Test MSE at the posterior mean reached 0.044116. Mean posterior standard deviations were 0.1082 and 0.0899. The ellipses show the predicted distributions for five inputs.

![Per-image Gaussian parameters and decoded means](emnist_vae_encoder.png)

![First-coordinate traversal at zero on the second coordinate](decoded.png)

## Limitations

This balanced 10,000-image run has a different training budget from the matched width sweep. The fixed horizontal slice below covers only a narrow part of the plane.

## Next experiment

Vary the KL coefficient on matched data and measure how uncertainty and reconstruction change per class.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 02-representation-learning/posterior-parameters
python ../../shared/snapshots.py decode
# Rebuild the per-image parameter table and figure locally
python train.py "$EMNIST"
python figure.py
```

[train.py](train.py) · [result.log](result.log)
