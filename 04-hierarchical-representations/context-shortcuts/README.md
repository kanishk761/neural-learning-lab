[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# Is the model identifying meaning or following orientation?

An upright two-loop mark can indicate eight. A horizontal one may indicate infinity. A task with both interpretations at each pose can expose a shortcut.

## Setup

Train logistic classifiers with 400 synthetic styles and test on 160 unseen styles per seed (41–43). Couple meaning to pose, swap that association at test time, then balance all combinations. In the final control add an explicit context bit.

## Results

The biased pixel classifier scored 100% on matching examples, 0% when the correlation reversed and 50% on balanced combinations. A supplied context bit restored 100% on the balanced test. Each seed produced the same pattern.

## Limitations

Identical pixels appear with both targets in the balanced data, so the image-only ceiling is 50% by construction. The context bit gives away the intended interpretation.

## Next experiment

Replace the bit with a noisy surrounding expression. Hold out expression templates and measure whether the model follows the surrounding symbols when pose conflicts.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 04-hierarchical-representations/context-shortcuts
python latent_shortcut_sanity.py --output repeat.json
```

[shortcut_results.json](shortcut_results.json) · [latent_shortcut_sanity.py](latent_shortcut_sanity.py)
