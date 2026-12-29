[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# Can a decoder warm-up preserve class positions?

A randomly initialized decoder can send strong gradients into a pretrained encoder. Delay those updates and measure retention.

## Setup

Place five targets on a radius-two pentagon. Pretrain the encoder for 12 epochs. Compare immediate joint training, four frozen-encoder epochs followed by 12 joint epochs, and a random start. Match decoder initialization and minibatch order within each of three seeds.

## Results

Final nearest-target accuracy averaged 78.98% with warm-up and 9.66% with immediate joint training. Test MSE was .03990 and .04004 respectively, versus .04059 for the random start.

![Seeded and warm-up representations on common examples](latent_maps.png)

## Limitations

The warm-up changes the number of encoder updates and resets Adam. Fixed-target retention measures alignment with the original coordinates, while reconstruction measures pixel quality.

## Next experiment

Match encoder update counts and isolate the optimizer reset. Compare fixed-target accuracy with neighborhood purity after alignment.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 06-learning-dynamics/decoder-warmup
python train.py "$EMNIST"
python evaluate.py "$EMNIST"
python figure.py
```

[scores.csv](scores.csv) · [centers.csv](centers.csv)
