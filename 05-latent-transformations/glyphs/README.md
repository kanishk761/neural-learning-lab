[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# Where do 8, ∞ and x fall in a shared space?

An early visualization appeared to put x between two looped symbols. Vary the symbol set and bottleneck width to see how much the visual impression depends on the chosen model.

## Setup

Use seven HASYv2 scripts with 13 embedded VAE fits. Variants add x, 0 and lowercase o, introduce ±45° versions of 8, then remove x again. The gallery sweeps the first coordinate from −2 to 2 with all other coordinates at zero in 2D through 5D models.

## Results

Some slices pass through crossed strokes and others through blurred loops. The same coordinate value gives different outputs across fits. The gallery records what each decoder produces along a specific line.

![Nine coordinates for each of thirteen trained decoders](traversal.png)

## Limitations

The position of x remains an exploratory observation. A slice through the origin cannot establish that one class lies between two others in the full space.

## Next experiment

Project the held-out x centroids onto the line between the 8 and ∞ centroids, report orthogonal distances and repeat across seeds and shuffled labels.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 05-latent-transformations/glyphs
python traverse.py
```

[traverse.py](traverse.py) · [infinity_vae.py](infinity_vae.py) · [tilted_eights_vae.py](tilted_eights_vae.py) · [eights_infinity_rotations.py](eights_infinity_rotations.py)
