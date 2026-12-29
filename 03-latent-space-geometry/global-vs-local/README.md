[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# Do similar latent maps preserve the same neighbors?

A visual ordering can survive even if the exact handwriting samples next to each other change. Test global and local agreement separately.

## Setup

Match 27,766 test images by index. Compare a fixed autoencoder (AE) with three 1D VAE fits using posterior means. Rank 100,000 pairs by distance and compare the ten nearest other images for every query. At higher widths there is one VAE fit per width.

## Results

The 1D models mostly agree about order, yet share under 0.5% of their nearest neighbors.

| Metric | Across three 1D VAE seeds |
| --- | ---: |
| Absolute Spearman correlation of coordinates | 0.965–0.967 |
| Spearman correlation of distances | 0.739–0.746 |
| Shared top-ten neighbors | 0.475–0.489% |
| Same-class neighbors, AE | 60.6% |
| Same-class neighbors, VAE | 74.4–75.8% |

A sign flip reverses the ordering without changing distances. For two independent random sets of ten neighbors the expected overlap fraction is 10 / 27,765, about 0.036%. Even the small measured overlap exceeds that reference. At eight dimensions, one pair of fits shared 46.9% of neighbors.

![Original rank correspondence and a within-class shuffle](emnist_rank_shuffle.png)

![Comparison of AE and VAE geometry](emnist_ae_vs_vae.png)

## Limitations

The comparison fixes the AE and varies VAE seeds. Within-class ranks vary considerably. The design cannot attribute the effect to KL regularization alone.

## Next experiment

Measure AE versus AE and VAE versus VAE stability at each width. Sweep neighborhood size and compare within each character.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 03-latent-space-geometry/global-vs-local
# First run bottleneck-sweep and class-diversity
(cd ../../02-representation-learning/scalar-vae && python train.py "$EMNIST")
python references.py
for run in 1-606 1-919 2-2312 4-2312 8-2312 16-2312; do
    (cd "$run" && python ../train.py "$EMNIST" "${run%-*}" "${run#*-}")
done
python compare.py references/ae.zip references/vae.zip
python ranks.py references/ae.zip references/vae.zip
```

[comparison.csv](comparison.csv) · [compare.py](compare.py) · [ranks.py](ranks.py)
