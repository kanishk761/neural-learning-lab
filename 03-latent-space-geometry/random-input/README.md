[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# Does fresh noise teach a decoder to generate diverse ones?

Replace the single input with a new random pair at every presentation. This tests whether variation alone can explain target-specific detail.

## Setup

Pair each handwritten 1 with independent Gaussian inputs. Match the single-point architecture, 16 epochs and three seeds. Evaluate the output variance relative to the 6,330 real test images.

## Results

Average test MSE was 0.032228. The outputs retained only about 0.134% of the test set’s pixel variance. A near-constant mean prediction is effective under this objective.

![Decoder outputs with independent random inputs](emnist_noise_decoder.png)

## Limitations

There is no consistent information about the target in the supplied noise. A denoising model has a different training signal.

## Next experiment

Introduce a controlled correlation between the noise and the target and measure when instance-level detail appears.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 03-latent-space-geometry/random-input
# Run the frozen-encoder study for the comparison plot
python noise.py "$EMNIST"
python plot.py
```

[noise_scores.csv](noise_scores.csv) · [noise.py](noise.py)
