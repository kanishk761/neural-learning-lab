"""Evaluate all 13 embedded decoders along coordinate 1. No HASYv2 download."""
from importlib import import_module
import matplotlib.pyplot as plt
import numpy as np

models = ["infinity_vae", "glyph_vae_x", "five_glyph_vae", "infinity_multidim_vae",
          "glyphs_multidim_vae", "tilted_eights_vae", "eights_infinity_rotations"]
fig, axes = plt.subplots(13, 9, figsize=(10, 12))
row = 0
for name in models:
    m = import_module(name)
    for dim in getattr(m, "DIMENSIONS", [2]):
        z = np.zeros((9, dim), dtype="f")
        z[:, 0] = np.linspace(-2, 2, 9)
        weights = m.load_weights(dim) if dim > 2 else m.load_weights()
        pixels = m.decode(weights, z).reshape(9, m.SIDE, m.SIDE)
        assert np.isfinite(pixels).all() and pixels.min() >= 0 and pixels.max() <= 1
        for j, image in enumerate(pixels):
            ax = axes[row, j]
            ax.imshow(image, cmap="gray_r", vmin=0, vmax=1)
            ax.set_axis_off()
            if row == 0:
                ax.set_title(f"{z[j, 0]:g}")
        axes[row, 0].text(-0.15, .5, f"{name}  /  {dim}D", transform=axes[row, 0].transAxes,
                          ha="right", va="center", fontsize=9)
        row += 1
assert row == len(axes)
fig.suptitle("HASYv2    /    First latent coordinate, other coordinates fixed at zero", y=.988)
fig.subplots_adjust(left=.32, right=.98, top=.94, bottom=.02, wspace=.02, hspace=.13)
fig.savefig("traversal.png", dpi=140)
