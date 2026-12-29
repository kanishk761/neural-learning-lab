[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# Can one coordinate pair specify the whole character?

If a decoder also receives a class label, the same point may generate several characters. Compare that design with a decoder forced to use the code alone.

## Setup

Evaluate six saved 2D models on 16 × 16 glyphs from 0, 1, 3, A, B and O. Use 360 synthetic examples and 1,200 balanced EMNIST test examples. A family is either a letter or a digit. The synthetic conditional models vary the supervision of style.

## Results

With real handwriting, the decoder given a family label achieved the lowest MSE in this small comparison.

| EMNIST model | MSE at the mean | Prediction from the code |
| --- | ---: | --- |
| Conditional on true family | .03672 | No classifier |
| Shared code, family head | .03841 | 74.83% family |
| Shared code, character head | .03853 | 80.42% character |

Synthetic conditional models scored .01043 and .01052 MSE. Their classifiers read pixels. The synthetic shared-code model scored .01591 and classified from the mean. All three reached 100% on this simple synthetic test.

## Limitations

The classifiers solve different tasks and have different inputs. Supervised family labels supply the hierarchy. These scores cannot demonstrate discovery of shared parts.

## Next experiment

Withhold a particular combination of stroke and character. Test whether changing a shared stroke code transfers across families without changing identity.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 04-hierarchical-representations/shared-vs-conditioned
python family_eval.py
# Include the real handwriting evaluation
python family_eval.py --data "$EMNIST"
```

[family_eval.py](family_eval.py) · [evaluation.csv](evaluation.csv)
