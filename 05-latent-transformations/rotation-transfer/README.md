[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# Can a rotation learned on 8, A and F transfer to 6, R and 2?

A fixed offset moves every latent code by the same amount. A matrix can change the displacement according to the starting code. Does that flexibility help on handwritten shapes whose rotated views were withheld?

## Setup

Use EMNIST ByClass, a 24D VAE and five initializations on one split. Show 8, A and F upright and at 45°, 90° and 180°. Show 6, R and 2 upright only. For 600 new examples of those last three characters, score 1,800 requested turns by foreground intersection over union (IoU) at threshold 0.5.

## Results

The joint matrix gave the highest held-out overlap. Its advantage over the joint offset was 0.182 IoU.

| Transformation | Held-out IoU, mean ± SD |
| --- | ---: |
| Average offset after VAE training | .256 ± .002 |
| Jointly learned offset | .478 ± .007 |
| Ridge matrix after VAE training | .587 ± .007 |
| Jointly learned matrix | .660 ± .006 |

Composition is less reliable. Applying the joint 90° map four times gave .581 IoU against the original, below ordinary upright reconstruction at .752.

![Predicted turns of new examples from the three transfer classes](emnist-rotations.png)

## Limitations

The matrix has 24 times as many transformation parameters as the offset. Every character appeared upright during training. Angles were supplied and initialization seeds share a split.

## Next experiment

Match parameter counts with low-rank operators. Hold out entire characters, then measure a 90° turn obtained by applying a learned 45° operator twice.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 05-latent-transformations/rotation-transfer
python prepare.py "$EMNIST"
python train.py 4
python evaluate.py
python report.py
python composition.py
python directions.py
```

[summary.csv](summary.csv) · [per_seed.csv](per_seed.csv) · [by_glyph_angle.csv](by_glyph_angle.csv) · [composition.csv](composition.csv) · [alignment.csv](alignment.csv) · [METHODS.md](METHODS.md)
