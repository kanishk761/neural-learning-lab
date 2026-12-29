# Neural Learning Lab

**Can a model learn a useful operation once and reuse it on a different shape?** Start with a handwritten 8. Turn it sideways and it looks like ∞. That raises three separate questions. What shape did the model encode? Can it change the orientation? What tells it which symbol the writer meant?

This collection follows those questions through **25 small studies**. Each page explains the motivation, setup, results, limitations and next experiment. Figures are static snapshots of saved runs.

## Start here · Rotation transfer

During training, the model saw **8, A and F** at several angles. It saw **6, R and 2** only upright. The test asks it to rotate new examples of those last three characters.

| Operation on the latent code | Mean foreground overlap ↑ |
| --- | ---: |
| Add the average displacement | 0.256 |
| Learn an offset jointly with the VAE | 0.478 |
| Fit a matrix to a frozen VAE | 0.587 |
| Learn a matrix jointly with the VAE | **0.660** |

The matrix can apply a different displacement depending on the starting code. It also has **24 times as many transformation parameters** as the offset. These are five-seed means on one EMNIST split. The next test is a comparison at matched capacity.

[Read the experiment](05-latent-transformations/rotation-transfer/) · [Inspect per-seed scores](05-latent-transformations/rotation-transfer/per_seed.csv) · [See what happens between angles](05-latent-transformations/continuous-rotation/)

<img src="05-latent-transformations/rotation-transfer/emnist-rotations.png" alt="Examples from seed 11. The last two columns apply learned matrices to sixes, Rs and twos." width="640">

## Three results worth a closer look

- **[A similar ordering can hide different neighbors.](03-latent-space-geometry/global-vs-local/)** Two one-dimensional encoders agreed closely on rank after allowing a sign flip. Their lists of ten nearest examples overlapped by less than 0.5% on average.
- **[A variance probe can read more than a single sample.](05-latent-transformations/posterior-audit/)** After aligning means, a probe predicted rotation from the log variances with 75.26% accuracy. The corresponding upper bound for an observer of one sampled latent was 54.90% on the finite test mixture.
- **[A perfect recognition score can hide collapse.](07-generative-models/sampler-comparison/)** Directly feeding back the predicted clean image produced one distinct rounded output across 512 starts. The classifier still called every output an eight.

![The last row repeats the same output across different starting noise.](07-generative-models/sampler-comparison/step-80.png)

## Explore all studies

| Section | Main question | Studies |
| --- | --- | ---: |
| [01 · Neural network fundamentals](01-neural-network-fundamentals/) | Compare the shape of an untrained network with the rules learned by models that approximate multiplication. | 2 |
| [02 · Representation learning](02-representation-learning/) | Vary bottleneck width, class diversity and posterior sampling on the same handwritten characters. | 6 |
| [03 · Latent space geometry](03-latent-space-geometry/) | Separate global order from local neighborhoods and probe what a decoder does with uninformative inputs. | 3 |
| [04 · Hierarchical representations](04-hierarchical-representations/) | Compare shared codes with conditional decoders, then test whether pose can substitute for context. | 2 |
| [05 · Latent transformations](05-latent-transformations/) | Follow the 8-to-∞ question from glyph traversals to rotation transfer, continuous paths and probes of posterior variance. | 4 |
| [06 · Learning dynamics](06-learning-dynamics/) | Track the first reconstruction updates and isolate the effects of warm-up, stroke shape and freezing the encoder. | 5 |
| [07 · Generative models](07-generative-models/) | Train a small denoising model and compare different reverse processes from the same initial noise. | 2 |
| [08 · Learning efficiency](08-learning-efficiency/) | Test when a shared filter saves examples and what happens when the task depends on position. | 1 |

## Run a first check

With Python 3.12, run these commands from the repository root. The checks work without external datasets.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

[Reproduction guide](REPRODUCIBILITY.md) · [Local data setup](datasets/) · [References](references/) · [Research roadmap](RESEARCH_ROADMAP.md)

## Scope

These are exploratory experiments with small models. AI tools assisted with implementation, analysis, documentation and reproducibility checks. The [proposals](research-proposals/) include reinforcement learning during pretraining and adaptive hierarchies. They are open questions and are excluded from the 25 completed studies.
