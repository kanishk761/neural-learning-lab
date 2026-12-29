[Neural Learning Lab](../README.md)

# Latent transformations

Follow the 8-to-∞ question from glyph traversals to rotation transfer, continuous paths and probes of posterior variance.

### [Where do 8, ∞ and x fall in a shared space?](glyphs/)

Some slices pass through crossed strokes and others through blurred loops. The same coordinate value gives different outputs across fits. The gallery records what each decoder produces along a specific line.

### [Can a rotation learned on 8, A and F transfer to 6, R and 2?](rotation-transfer/)

The joint matrix gave the highest held-out overlap. Its advantage over the joint offset was 0.182 IoU.

### [Can a decoder follow a continuous turn?](continuous-rotation/)

The periodic path averaged 0.6144 foreground IoU across the six held-out angles. The straight path averaged 0.3427. The 45° illustration below uses a familiar angle from VAE training and is excluded from that average.

### [Does aligning VAE means remove information about rotation?](posterior-audit/)

With pose supplied to the decoder, a probe could still recover orientation from log variance after mean alignment.

