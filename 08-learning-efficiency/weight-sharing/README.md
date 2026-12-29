[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# When does weight sharing reduce the data requirement?

A filter reused at several positions is efficient when position is irrelevant. A label reversal tests what happens when that assumption fails.

## Setup

Generate eight noisy 3 × 3 patches per example, with one horizontal or vertical bar. Compare one shared logistic filter and sum pooling (10 parameters) with eight independent filters (73 parameters). Match initial predictions. Evaluate 4,096 test cases per seed over 20 seeds.

## Results

Sharing helped at 16 examples, and the benefit shrank as training data grew. Reversing labels on the last four patches changed the outcome sharply.

| Task | Training size | Shared | Dense |
| --- | ---: | ---: | ---: |
| Orientation | 16 | 98.46% | 94.45% |
| Orientation | 512 | 99.80% | 99.68% |
| Reverse half | 512 | 49.90% | 99.66% |

Pooling discards which patch contained the bar. The reversed task requires exactly that information.

## Limitations

This is a deliberately balanced synthetic problem. Parameter count does not measure execution time or energy.

## Next experiment

Let a shared detector use a learned position-dependent sign. Sweep how often the rule changes across positions.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 08-learning-efficiency/weight-sharing
python learning_efficiency.py --seeds 20 --csv runs.csv
```

[learning_efficiency.py](learning_efficiency.py) · [learning_efficiency_runs.csv](learning_efficiency_runs.csv)
