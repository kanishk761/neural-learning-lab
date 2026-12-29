[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# Do scalar class targets survive reconstruction?

An encoder can learn an explicit class order before seeing a decoder. Track what remains after supervision ends.

## Setup

Map 0, 1, 2, 8 and O to −2, −1, 0, 1 and 2 for 12 epochs. Attach a decoder and jointly optimize reconstruction for 16 epochs. Compare against a random start over seeds 42, 606 and 919.

## Results

Average nearest-original-target accuracy fell from 66.4% to 11.8%. Final MSE averaged .05218 with pretraining and .05395 from a random start.

![Scalar class targets before and after reconstruction](emnist_class_seeding.png)

## Limitations

The nearest-target score is tied to absolute coordinates. Translating or rescaling the entire representation can reduce it even if the class order survives.

## Next experiment

Fit an affine alignment on validation examples and measure retained order on a disjoint test set.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 06-learning-dynamics/scalar-seeding
python train.py "$EMNIST"
python evaluate.py "$EMNIST"
python plot.py
```

[scores.csv](scores.csv) · [classes.csv](classes.csv)
