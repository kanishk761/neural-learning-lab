[Neural Learning Lab](../README.md)

# Representation learning

Vary bottleneck width, class diversity and posterior sampling on the same handwritten characters.

### [How much detail fits in 32 numbers?](baseline/)

Test MSE fell from 0.24001 at initialization to 0.008440. The saved examples show which stroke details survive the bottleneck.

### [What breaks as the bottleneck shrinks?](bottleneck-sweep/)

At one dimension, pixel MSE was 8.26 times the 32-dimensional baseline.

### [Does specializing on five characters improve reconstruction?](class-diversity/)

At width 32, MSE dropped from 0.007086 to 0.006287, an 11.27% reduction. The specialized model scored 0.006182 on its training images.

### [Can a single random variable encode five characters?](scalar-vae/)

Decoding the posterior mean gave 0.048739 test MSE on 27,766 images. A sweep from −2 to 2 passes through recognizable strokes and ambiguous blends.

### [What do the two means and standard deviations encode?](posterior-parameters/)

Test MSE at the posterior mean reached 0.044116. Mean posterior standard deviations were 0.1082 and 0.0899. The ellipses show the predicted distributions for five inputs.

### [When does a VAE reconstruct more accurately?](reconstruction/)

The ordering reverses between one and 32 dimensions.

