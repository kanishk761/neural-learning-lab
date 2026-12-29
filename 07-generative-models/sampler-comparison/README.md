[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# What happens if the clean prediction is fed straight back?

Using the denoiser output as the next input looks simple. Check whether different initial draws still lead to different outputs.

## Setup

Fix the trained network, 512 initial Gaussian draws and 80 model calls. Compare two DDPM reverse noise streams, deterministic DDIM and a feedback control. Count distinct outputs after clipping and rounding to eight bits.

## Results

DDPM A, DDPM B and DDIM each produced 512 distinct rounded images. Direct feedback left 22 after five calls and just one after ten. The classifier labeled all 512 final feedback outputs as eights, so recognition alone missed the collapse.

![Four samplers at step 80 with identical starting noise by column](step-80.png)

![Comparison of intermediate sampler states](samplers.png)

## Limitations

Exact uniqueness is a weak measure of perceptual diversity. The classifier is a five-nearest-neighbor diagnostic on small images.

## Next experiment

Vary the step count while holding the number of initial draws fixed. Measure pairwise distances and nearest training examples alongside recognition.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 07-generative-models/sampler-comparison
python compare.py
python chart.py
# Optional classifier evaluation
python evaluate.py "$EMNIST"
```

[compare.py](compare.py) · [checks.txt](checks.txt) · [metrics.txt](metrics.txt) · [Experiment.md](Experiment.md)
