[Neural Learning Lab](../README.md)

# Generative models

Train a small denoising model and compare different reverse processes from the same initial noise.

### [Can a small denoiser draw an eight?](digit-diffusion/)

On fixed held-out corruptions, clean-image MSE fell from 1.4779 to .09674 in the [−1, 1] intensity scale. The first row shows noisy states and the second shows clean predictions.

### [What happens if the clean prediction is fed straight back?](sampler-comparison/)

DDPM A, DDPM B and DDIM each produced 512 distinct rounded images. Direct feedback left 22 after five calls and just one after ten. The classifier labeled all 512 final feedback outputs as eights, so recognition alone missed the collapse.

