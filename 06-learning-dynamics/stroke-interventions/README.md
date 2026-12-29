[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# Why do handwritten ones spread so far?

Digit 1 occupied more of the latent plane than other classes. Change the strokes and see whether the spread follows the intervention.

## Setup

Use the random-start control from decoder-warmup. Retrain after applying a 3 × 3 maximum filter to ones or halving the width of twos. Apply each change to inputs and targets. Measure root mean square distance to the class mean across three seeds.

## Results

Thickening ones reduced their mean spread from 7.03 to 4.92. Narrowing twos increased theirs from 1.59 to 2.55.

![Stroke interventions and changes in within-class spread](emnist_stroke_spread.png)

## Limitations

Thickness, intensity and reconstruction difficulty change together. The absolute coordinate scale can also change between runs.

## Next experiment

Match total ink across transformations, normalize by global spread and measure sensitivity to movement along the local decoder directions.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 06-learning-dynamics/stroke-interventions
# Run decoder-warmup first
python shape_test.py "$EMNIST"
python evaluate.py "$EMNIST" ../decoder-warmup
python plot.py
```

[metrics.csv](metrics.csv) · [shape_test.py](shape_test.py)
