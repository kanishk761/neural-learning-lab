[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# Can a decoder follow a continuous turn?

A straight line between two codes may cut across unrelated shapes. Compare it with a curve that returns to its starting point after a full turn.

## Setup

First train the rotation-transfer models. Freeze each ordinary VAE and fit a periodic matrix using five sine and cosine harmonics on 30° training increments. Both paths share the same upright code and predicted 90° endpoint. Test at 10°, 20°, 40°, 50°, 70° and 80° across six characters and five seeds.

## Results

The periodic path averaged 0.6144 foreground IoU across the six held-out angles. The straight path averaged 0.3427. The 45° illustration below uses a familiar angle from VAE training and is excluded from that average.

![True rotation compared with straight and periodic paths at 45 degrees](check-45.png)

## Limitations

The periodic fit uses additional training views. Periodicity alone does not ensure that two successive turns act like one turn of the same total angle.

## Next experiment

Give both models the same angle samples, compare with a spline and measure errors on repeated small turns.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 05-latent-transformations/continuous-rotation
# After running the sibling rotation-transfer study
python prepare.py "$EMNIST"
python continuous.py
python visualize.py
```

[scores.csv](scores.csv) · [continuous.py](continuous.py) · [visualize.py](visualize.py) · [HOWTO.md](HOWTO.md)
