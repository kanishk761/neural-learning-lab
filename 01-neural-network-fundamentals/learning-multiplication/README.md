[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# Can a small network extrapolate multiplication?

A model can interpolate the training square accurately and still miss the rule outside it. Multiplication gives an exact reference at any input.

## Setup

Fit xy on 128 uniform pairs from [−1, 1]² with Adam for 1,500 steps. Compare 32 hidden units (129 parameters) with 18 products of learned affine pairs (127 parameters). Evaluate inside the square and on the part of [−2, 2]² outside it. Report median root mean squared error across 20 seeds.

## Results

The best ordinary activation inside the square was tanh. ReLU gave lower error outside it.

| Hidden unit | Inside | Outside |
| --- | ---: | ---: |
| ReLU | 0.01346 | 0.4843 |
| tanh | 0.00901 | 0.5358 |
| Sigmoid | 0.01440 | 0.6632 |
| Affine pair product | 5.70 × 10⁻¹⁷ | 2.77 × 10⁻¹⁶ |

The product network can express this quadratic exactly. Its residual is close to floating-point precision.

## Limitations

The task favors a multiplicative unit by construction. Equal parameter counts would still leave differences in computation and optimization.

## Next experiment

Hold parameter and training budgets fixed on a mixed set of quadratic, periodic and piecewise targets. Select the architecture without seeing the extrapolation results.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 01-neural-network-fundamentals/learning-multiplication
python ../../08-learning-efficiency/weight-sharing/learning_efficiency.py --seeds 20 --csv runs.csv
```

[learning_efficiency.py](../../08-learning-efficiency/weight-sharing/learning_efficiency.py) · [learning_efficiency_runs.csv](../../08-learning-efficiency/weight-sharing/learning_efficiency_runs.csv)
