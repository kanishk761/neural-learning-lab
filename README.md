# Neural Learning Lab

Can a model learn a transformation on one set of characters and apply it to another?

In this EMNIST study the model saw **8, A and F** at four orientations. It only saw **6, R and 2** upright. On held-out rotations of the latter three, a learned matrix achieved **0.660** mean foreground intersection over union, compared with **0.478** for a jointly trained offset. Both scores average five initializations on one split. The matrix uses 24 times as many transformation parameters.

![Rotation transfer to 6, R and 2](05-latent-transformations/rotation-transfer/emnist-rotations.png)

[Study protocol](05-latent-transformations/rotation-transfer/METHODS.md) · [Scores by seed](05-latent-transformations/rotation-transfer/per_seed.csv) · [Composition checks](05-latent-transformations/rotation-transfer/composition.csv)

These exploratory studies use AI-assisted implementation and analysis. Datasets stay local.
