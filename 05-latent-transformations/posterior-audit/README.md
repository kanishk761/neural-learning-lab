[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# Does aligning VAE means remove information about rotation?

A Gaussian encoder emits both a mean and a variance. Orientation might be easy to read from the variance vector even when a single random draw conveys very little.

## Setup

Pair each scikit-learn digit with a 90° turn. Train 8D VAEs for 60 epochs on one stratified split (17), with seeds 41–43. Compare no alignment, mean alignment and joint mean and log-variance alignment. Repeat with and without a pose input to the decoder. Fit logistic probes on encoder outputs.

## Results

With pose supplied to the decoder, a probe could still recover orientation from log variance after mean alignment.

| Penalty | Pose from mean | Pose from log variance | Digit from mean | Upper bound for pose from one draw |
| --- | ---: | ---: | ---: | ---: |
| Mean only | 56.11% | 75.26% | 83.37% | 54.90% |
| Mean and log variance | 54.96% | 54.70% | 81.78% | 52.75% |

These are averages across three seeds. The probe receives all eight log variances. An observer of a single sampled code receives a different input. For each source digit, the optimal binary decision has accuracy (1 + TV) / 2, where TV is the total variation distance between the two posteriors. Bounding TV with the smaller directional KL divergence via Pinsker’s inequality and averaging gives the last column. Revealing the source index could only help the observer.

Swapping the two log variances within a pair increased mean summed reconstruction cross-entropy by only 0.00185 per image in the mean-only condition.

## Limitations

The bound covers this balanced finite test mixture and one draw. It does not apply to repeated draws, direct parameter access or a new distribution. Probe accuracy alone cannot show that the decoder uses the signal.

## Next experiment

Repeat over independent splits, sweep the penalty and compare one-sample and multiple-sample classifiers at matched digit accuracy.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 05-latent-transformations/posterior-audit
python rotation_pilot.py
python rotation_audit.py > repeat.csv
```

[rotation_audit.csv](rotation_audit.csv) · [rotation_audit.py](rotation_audit.py) · [rotation_pilot.py](rotation_pilot.py)
