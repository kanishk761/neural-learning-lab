[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# How useful is a frozen random encoder?

Compare a fixed random projection with constant inputs and a learned encoder to isolate how much instance information survives before training.

## Setup

Use all 38,374 training and 6,330 test images of digit 1. Freeze a random 784 → 128 → 2 encoder and train the decoder for 16 epochs. Compare with joint training from identical initialization and the same batches across seeds 42, 606 and 919.

## Results

Test MSE averaged .02097 for the frozen random encoder, .01165 with joint learning and .03218 for the training mean image. The fixed projection still carried information about each input.

![Frozen versus jointly trained encoders and mean baseline](emnist_frozen_encoder.png)

## Limitations

This single-class task has limited variation. The result gives no guarantee about semantic features or transfer to new classes.

## Next experiment

Compare a Gaussian linear projection and PCA at the same widths, then extend to several characters.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 06-learning-dynamics/frozen-encoder
python experiment.py "$EMNIST"
python results.py "$EMNIST"
```

[scores.csv](scores.csv) · [experiment.py](experiment.py) · [results.py](results.py)
