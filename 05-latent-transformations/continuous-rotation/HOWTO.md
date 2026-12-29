# Continuous EMNIST rotations

Run python continuous.py followed by python visualize.py in this directory with Python 3.12 and the packages listed in requirements.txt. The score table contains all five runs. Generate the maps locally. Each map file holds 10 matrices of shape 24 by 24. Run `python prepare.py "$EMNIST"` first. First run the rotation-transfer study to train the weights in its directory. The subset came from the previous experiment on EMNIST ByClass IDX files.

## What is learned

Each z is a row vector of 24 posterior means for an upright image. The VAE remains fixed. One common operator per seed maps z to z M(angle). M is the identity plus a weighted sum of ten matrices. For k from 1 through 5 the weights are cos(k angle) minus one and sin(k angle). This ensures M(0) is exactly the identity, makes the latent path smooth and periodic, and allows arbitrary angular resolution. It does not enforce orthogonality, equal speed, exact image rotation, or the group composition law. Evaluate each angle from the original z.

The fitting set contains 1,000 upright training samples each of 8, A and F. Angles run from 0 through 330 degrees in 30 degree steps with counterclockwise image rotations around the center on a fixed canvas. First fit a ridge regression of each latent displacement on the upright code with ridge penalty 1. Then project these residual matrices onto the periodic basis by least squares. The frozen standard VAE had previously seen 0, 45, 90 and 180 degree images of these three training classes, plus upright 6, R and 2. The data arrays come from the original study. prepare.py documents the split.

## Evaluation

Both paths use exactly the same starting code and predicted 90 degree endpoint. The straight baseline linearly interpolates those two codes. The learned periodic path uses additional training angles, so this is a comparison of paths and not an equal supervision comparison. Ground truth is a direct image rotation of an unseen input. The test angles of 10, 20, 40, 50, 70 and 80 degrees are absent from both training grids. IoU is the per-image overlap of foreground pixels thresholded at 0.5, averaged across 200 images per glyph, six angles and five VAE seeds. Test images repeat across angles and seeds. No tuning on the test scores. The preview uses the second 8 in the test subset because its loops are clearer than the first. Each frame decodes its own latent code and the separate reference shows actual pixel rotation. Some handwriting detail is lost. This is an interpolation pilot, not evidence of unsupervised angle discovery.
