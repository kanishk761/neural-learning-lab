[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# Can a small denoiser draw an eight?

Study a complete reverse process in a domain where every intermediate estimate can be inspected.

## Setup

Downsample 33,946 handwritten training eights to 14 × 14. Train three 256-unit SiLU layers with time features and 240,580 parameters. Predict clean pixels from a cosine noise process over 12,000 updates, training seed 18. Generate with 80 stochastic steps at seed 42.

## Results

On fixed held-out corruptions, clean-image MSE fell from 1.4779 to .09674 in the [−1, 1] intensity scale. The first row shows noisy states and the second shows clean predictions.

![Noisy states and clean-image predictions across 80 steps](eights.png)

## Limitations

This measures denoising error on one digit. It leaves novelty, diversity and class coverage open.

## Next experiment

Compare clean-image and noise prediction under matched training budgets. Break down error by noise level.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 07-generative-models/digit-diffusion
python diffusion.py --seed 42
# Optional redraw with local reference images
python plot.py "$EMNIST"
```

[training.log](training.log) · [diffusion.py](diffusion.py) · [METHODS.md](METHODS.md)
