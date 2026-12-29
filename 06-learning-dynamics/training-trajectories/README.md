[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# When do the seeded clusters move?

End-of-epoch snapshots may miss a rapid change in the first few batches. Track the same examples throughout reconstruction.

## Setup

Replay seed 42 from the decoder warm-up study on 400 held-out examples per class. Use 245 batches per epoch and verify weights at epochs 1, 4 and 16. The warm-up encoder is frozen through batch 980, so its batch-three screenshot uses the unchanged starting positions.

## Results

In the immediate joint run, the median distance from the origin fell from 1.873 to 0.598 in three batches. It reached 3.968 by batch 3,920. The initial contraction was temporary.

![Position of the same 2000 examples before reconstruction](start.png)

![Three batches of reconstruction](early.png)

![Positions after 3920 batches](final.png)

## Limitations

Radius depends on the choice of origin and scale. Its decrease alone does not diagnose loss of information. This trajectory covers one seed.

## Next experiment

Log per-layer gradient norms and neighbor retention for the first 100 updates across multiple seeds.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 06-learning-dynamics/training-trajectories
# Run decoder-warmup first
python replay.py "$EMNIST" ../decoder-warmup
python summaries.py
python ../../shared/snapshots.py training
```

[milestones.csv](milestones.csv) · [replay.py](replay.py) · [summaries.py](summaries.py)
