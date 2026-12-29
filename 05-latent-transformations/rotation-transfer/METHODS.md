# Rotation transfer on handwritten EMNIST characters

A shared 24-dimensional Gaussian VAE can support a reusable linear map for each tested turn. On the held-out character rotations, fitting matrices after ordinary VAE training raised mean foreground intersection over union from 0.256 with average offsets to 0.587. Jointly training the matrices and VAE reached 0.660. The matrices used 24 times as many transformation parameters as offsets. This experiment tests transfer given paired examples of each angle. It leaves unsupervised discovery and transfer to entirely new character classes open.

## How to reproduce

Use Python 3.12 in the extracted directory. Rebuild the subset before evaluation with `python prepare.py "$EMNIST"`. Train the models locally with the command below. Allow about 600 MB of working storage for temporary prediction arrays.

```bash
python -m pip install -r requirements.txt
python train.py 4
python evaluate.py
python report.py
python composition.py
python directions.py
```

To retrain all 20 models, run the following command before evaluation. It overwrites weights in the working copy. Change 4 to the preferred number of worker processes. Each worker uses one BLAS thread. Numerical results may vary across platforms.

```bash
python train.py 4
```

To regenerate train.npz and test.npz, run the following step before training. Supply the directory containing the four original emnist-byclass train/test image and label IDX gzip files. The local subsets came from EMNIST ByClass. Dataset credit goes to Cohen, Afshar, Tapson and van Schaik, EMNIST, 2017. No font rendering is involved.

```bash
python prepare.py /path/to/emnist-files
```

## Split and inputs

- The glyph order is 8, A, F, 6, R, 2. EMNIST ByClass label IDs are 8, 10, 15, 6, 27, 2. Byte images were transposed to upright, normalized to [0,1] and kept at 28 by 28 pixels. Sampled without replacement using seeds 749 and 750 for the official train and test sets. Each archive contains original zero-based IDX row numbers under ids. The extraction script rejects exact image matches between train and test.
- Training used 1,000 examples per class. Each 8, A and F appeared upright and at 45°, 90° and 180° counterclockwise. Each 6, R and 2 appeared only upright. The resulting 15,000 training views come from 6,000 distinct source samples. The 45° turn uses bilinear interpolation and a fixed black canvas. Right angle turns are exact array permutations. Handwriting naturally varies in slant.
- Evaluation used 200 other examples per class. The held split has 1,800 rotated targets from 600 samples of 6, R and 2. The seen split has 1,800 rotated targets from 600 new samples of 8, A and F. Seen refers to availability of rotations during training. Test images never enter optimization or fitting. Each prediction starts from only the upright test image and the requested angle. All settings were fixed for five initializations on one split. No checkpoint selection was performed.
- In train.npz the image array is [1000,15,784] with the four views grouped by glyph for 8, A and F, then the three remaining upright images. In test.npz it is [200,6,4,784]. Angle indices 0 through 3 denote upright, 45°, 90° and 180°.

## Models

The shared encoder uses 784 → 192 → two 24-dimensional outputs for mean and log variance. The decoder uses 24 → 192 → 784 sigmoid outputs. Hidden layers use a leaky ReLU with slope 0.1. Training uses reparameterized Gaussian samples, summed binary cross-entropy per image and analytic KL to a standard normal. Adam uses 4,000 updates over 32 epochs, 120 views per step, initial learning rate 0.0015 with cosine decay, and five epochs of KL warmup. Seeds 11, 22, 33, 44 and 55 share corresponding initialization, minibatches and noise draws across architectures. All predictions use posterior means. train.py verifies numerical directional derivatives of the manual gradients before each experiment.

| CSV key | Method | Transformation data |
|---|---|---|
| vae | Standard VAE, final KL weight 1 | Mean paired difference per angle after training |
| beta | β-VAE, final KL weight 4 | Mean paired difference per angle after training |
| add | Joint additive VAE | A learned 24-vector per angle |
| linear | Joint matrix VAE | A learned 24×24 matrix per angle, initialized to identity |
| ridge | Frozen standard VAE control | A least-squares matrix per angle with ridge penalty 1 fitted to the same 3,000 upright and rotated pairs per angle. Reuses the vae weights |
| identity | No change | Copies upright pixels |
| target | Reference | Actual rotated pixels for metric calibration |

For add and linear, the extra loss averages the decoder's summed binary cross-entropy on transformed means against the paired rotated views, plus half the squared distance to their posterior means. These two terms use only 8, A and F pairs. Training always maps from upright to one of three known angles. No glyph label enters the network. Each angle has its own parameters. There is no composition or orthogonality constraint. Learned matrices act on row vectors. The fitted ridge maps are recomputed by evaluate.py. Unused identity matrices and unused zero offsets in weight files are initialization placeholders.

## Reading the results

| Model | Seen IoU | Held IoU ± SD | Both checks on held set |
|---|---:|---:|---:|
| Copy upright | 0.215 | 0.225 | 0.00% |
| Standard VAE + offset | 0.250 | 0.256 ± 0.002 | 0.02% |
| β-VAE + offset | 0.237 | 0.248 ± 0.004 | 0.29% |
| Joint additive | 0.671 | 0.478 ± 0.007 | 45.37% |
| Frozen VAE + matrix | 0.692 | 0.587 ± 0.007 | 86.89% |
| Joint matrix | 0.735 | 0.660 ± 0.006 | 90.38% |

- Primary metric iou is the mean intersection over union of the ink pixels at threshold 0.5 per example. An exact match is 1. mse uses all grayscale pixels.
- pose chooses the closest of four rotations of that exact test image by cosine similarity. recognition reverses the requested rotation and classifies the resulting image by five nearest neighbors among 6,000 upright training images using cosine similarity. The six-way classifier uses the sum of similarities to break vote ties. both requires both tests to pass. These diagnostics depend on the candidate pool and the classifier. Even exact held-out targets pass both checks only 97.33% of the time. The measures do not establish semantic understanding or human legibility.
- upright_iou rates ordinary reconstruction of upright inputs. twice90_iou rates two successive 90° operations without decoding in between, against the true 180° target. The joint matrix scored 0.600 on two 90° steps and 0.674 on a single 180° step. Four 90° steps scored 0.581 against the original, below its 0.752 upright reconstruction IoU. Repeated use loses detail. No-loss cyclic behavior has not been established.
- summary.csv gives means and sample standard deviations across initialization seeds, not uncertainty across independent datasets. per_seed.csv and by_glyph_angle.csv provide breakdowns. composition.csv measures repeated turns. alignment.csv measures the cosine of each true latent displacement with the mean training offset, averaged over samples, and the norm of that offset divided by the mean individual displacement norm. The true rotated codes are used only to diagnose alignment.
- The gallery uses the first sampled test example for each held glyph and seed 11. Columns show unthresholded decoder intensity. To inspect another example, call report.gallery(sample=1,seed=22) after evaluation. It overwrites the gallery.
- The pilot uses only three source and three transfer characters. It tests a supervised transformation in a small domain. It does not compare against pixel rotation as a solution, which is already known exactly, or establish that latent coordinates carry rotation as a single interpretable feature. A useful next test would train only a 45° map and evaluate composed turns on a fresh split.
