[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# Does specializing on five characters improve reconstruction?

Measure the effect of changing the training distribution while keeping the evaluation images identical.

## Setup

Compare the 62-class models with models trained on the first 125,000 eligible images of 0, 1, 2, 8 and uppercase O. Evaluate each pair on all 27,766 test images of those five characters.

## Results

At width 32, MSE dropped from 0.007086 to 0.006287, an 11.27% reduction. The specialized model scored 0.006182 on its training images.

![Matched test images across the two training distributions](paired_comparison.png)

## Limitations

Specialization also increases exposure to each retained class. The baseline here uses a narrower test set than the all-class study.

## Next experiment

Match the number of examples per retained class, vary the distractor classes and report repeated-seed differences.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 02-representation-learning/class-diversity
# Run bottleneck-sweep first
python train_all.py "$EMNIST" --workers 1
python evaluate.py "$EMNIST"
python plot.py
```

[metrics.csv](metrics.csv) · [emnist_train_test.csv](emnist_train_test.csv) · [train_all.py](train_all.py)
