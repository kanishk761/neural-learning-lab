# Shared structure, pose, and meaning: a concrete research design

Prepared December 4, 2026. Status: proposed architecture and experimental protocol, with a separately executed synthetic shortcut diagnostic. No generative model has been trained as part of this deliverable.

## Goal

Learn representations in which an idealized 8 and infinity symbol share a two-loop geometric representation, can differ in orientation, and can have different mathematical interpretations when context supports that difference. Ultimately, discover a reusable part library and grow its structure only when useful.

The central claim to test is functional: changing one represented factor should change the corresponding output while preserving the others. Visually separated clusters do not establish this.

## 1. Specify what counts as the same thing

An image rotated by 90 degrees may resemble another conventional symbol. That transformation alone does not settle its intended meaning. A rotated numeral can still mean eight in an appropriate expression. Conversely, an ambiguous drawing can receive different interpretations under different contexts.

Use three distinct targets:

- **Structure:** loop/stroke topology and canonical geometry, allowing continuous style variation.
- **Pose:** orientation, position, and scale of the drawing.
- **Meaning:** its task-relevant interpretation given visual evidence and context.

These are factors of a representation, not necessarily three statistically independent quantities. Do not penalize legitimate correlations indiscriminately.

For an ideal symmetric two-loop figure, orientation is defined modulo pi: 180-degree rotations are visually equivalent. A pilot pose head should use cos(2 theta), sin(2 theta), rather than an unconstrained Gaussian angle. Shape and semantic latent blocks can remain Gaussian. Other shapes can have different symmetry groups; a circle's orientation cannot be recovered from its pixels.

## 2. The first model: shared visual structure with explicit pose

Start with a standard single-block VAE as the baseline. For the first candidate factorization, let:

```
q_s(s | image): Gaussian structure posterior
q_p(p | image): pose estimate or circular posterior
q_m(m | image, context): Gaussian semantic posterior
```

Suggested small pilot sizes: 8 structure coordinates, a 2-coordinate periodic orientation head, and 8 semantic coordinates. These are starting settings, not established optimal dimensions.

Use restricted computation paths:

1. A canonical image decoder receives only s.
2. A differentiable spatial transformer applies p to that decoded image.
3. A semantic task head receives m and a query and predicts the interpretation or answer.
4. The semantic encoder can use both the image and context. Context is required during training to distinguish interpretations unsupported by pixels alone.

The image renderer has no semantic-latent input. This prevents it from using meaning as an extra reconstruction channel. It does not, by itself, prevent semantic information from appearing elsewhere. Test residual leakage empirically.

The known rotation operation is an explicit inductive bias. This pilot tests learning a useful shape representation under known transformations; it does not discover the transformation group from scratch.

## 3. Training data must break the shortcut

Build a controlled synthetic dataset first. Generate base shapes, handwriting-like distortions, positions, scales, orientations, and context/meaning targets. Include one-loop, two-loop, and open-stroke controls: if every image has two loops, a constant structure latent could falsely appear successful.

Create paired interventions:

| Pair | Preserved | Changed | Intended learning signal |
| --- | --- | --- | --- |
| Same base geometry at different orientations | Structure and intended meaning, with context fixed | Pose | Structure and meaning consistency; pose equivariance |
| Same exact pixels under two informative contexts | Structure and pose | Interpretation | Meaning must use context |
| Different base shapes at matching pose/context | Pose and context | Structure | Structure cannot collapse |
| Different stylistic renderings of the same geometry | Coarse structure | Appearance | Define explicitly whether style is retained within structure or separated later |

Do not call these pairs fully unsupervised: the generator supplies controlled transformations, and context-associated targets provide semantic supervision. Later experiments can reduce that supervision.

Split by base shape and style before creating augmentations. All transformed versions of one source must stay in the same partition. Hold out combinations of pose, context, and geometry. Report both matching-distribution and correlation-shift performance.

For arithmetic semantics, label prediction is only the first checkpoint. A separate task phase can train finite-eight-plus-k versus positive-infinity-plus-finite-k examples and evaluate held-out operands and query forms. That still demonstrates only a small supplied rule family, not general mathematical understanding.

## 4. An explicit objective

Use the following schematic regularized variational objective:

```
L = L_image_reconstruction
  + beta_s KL_structure
  + beta_m KL_semantics
  + lambda_pair L_structure_pair_consistency
  + lambda_pose L_pose_equivariance
  + lambda_sem L_semantic_task
  + lambda_swap L_intervention_reconstruction
```

This combines variational terms with auxiliary supervision; it is not a claim that every term is part of a single standard ELBO. A probabilistic pose prior would require its own appropriate KL term.

- **Pair consistency:** align structure posteriors for known rotation pairs. Compare means and uncertainties; aligning means alone can hide information in variances.
- **Pose equivariance:** predicted pose changes consistently with a supplied transformation, respecting angular periodicity.
- **Semantic task:** train the contextual interpretation or queried behavior. Gaussian KL alone cannot teach mathematical meaning.
- **Intervention reconstruction:** exchange pose codes between matched samples; the renderer should produce the known transformed target. Exchange context while holding pixels fixed; only semantic outputs should change when the target interpretation changes.

Start with normalized loss scales and warm up KL weights. Select weights on a validation partition. Include a reconstruction/distortion budget so invariance cannot be bought by discarding all visual detail.

Collapse is a failure: monitor active Gaussian dimensions, reconstruction, structural discrimination, and information retained in posterior variances. Independence penalties alone cannot certify semantic separation.

## 5. Preserve the adaptive-growth idea

Do not grow merely because a training loss plateaus. A plateau can reflect optimization failure, noise, or inadequate data.

Maintain a small set of candidate structural operations:

1. **Reuse:** explain a new occurrence using an existing component with a different pose.
2. **Split factors:** divide an overloaded latent block into factors with different intervention behavior.
3. **Decompose into parts:** explain one occurrence with multiple simultaneous child occurrences.
4. **Specialize:** branch into alternative types only when appropriate; this is an OR decision, unlike an AND composition of parts.
5. **Merge or prune:** remove redundant or unused components.

Train each candidate for a fixed budget and compare against both the current model given equal extra training and a parameter-matched wider model. Use a model-selection validation set separate from the final test set.

An initial acceptance score can be:

```
score = held_out_predictive_loss
      + alpha * encoded_latent_rate
      + gamma * model_and_graph_description_cost
```

Use consistent normalization and units. A naive parameter-count penalty is a heuristic, not an exact minimum-description-length calculation. Require improved held-out intervention behavior and no material retention degradation as additional acceptance conditions. Save and restore checkpoints when rejecting a candidate.

For part decomposition, small spatial support and a limited-capacity shared part renderer can make whole-character memorization harder. Reuse type parameters globally; each occurrence has its own pose and local variation. The result is a graph of shared types and per-example compositions, rather than isolated category trees.

The first split into structure/pose/meaning is supplied as a candidate by us. Automatically inventing such useful candidate decompositions is a subsequent research problem. Do not claim autonomous structure discovery from a successful hand-designed three-block experiment.

## 6. Tests that can falsify the proposal

| Test | Expected behavior | Failure interpretation |
| --- | --- | --- |
| Rotate image with fixed intended context | Pose changes; structure and meaning remain stable | Rotation shortcut or entanglement |
| Identical image, different informative contexts | Semantic prediction changes; visual reconstruction remains unchanged | Context ignored or visual/semantic outputs improperly coupled |
| Structure fixed, pose swapped | Correct rotated rendering | Pose latent unused or shape carries pose |
| Probe orientation from structure | Low predictability on balanced held-out pairs, while structure still reconstructs/discriminates | Residual leakage, or collapse if other abilities fail |
| Remove context on pixel-identical opposite-label pairs | Calibrated ambiguity | Overconfident unsupported semantics |
| Ablate shared part type in several concepts | Corresponding feature changes across all dependent concepts | Apparent sharing without causal use |
| New combination with few examples | Improvement over parameter- and budget-matched baselines | No demonstrated transfer benefit |
| Continue on new concept; reevaluate old ones | Retention remains acceptable | Shared-module edits cause forgetting |

Use several seeds and report uncertainty. For probes, report linear and small nonlinear probes and a supervised upper reference. Poor probe performance alone does not prove absence of information.

## 7. Baselines and scope

Compare: plain VAE; a larger dimension/parameter-matched VAE; a three-block model without pair/intervention losses; the same model with those losses; and later the shared-part adaptive model against an equally sized untied-part model. This distinguishes more capacity, known geometric bias, supervised factorization, and actual reusable structure.

A successful first result would establish controlled structure/pose separation and context-sensitive interpretation. It would not yet establish spontaneous discovery of parts, general mathematical meaning, or a solution to catastrophic forgetting.

## 8. Executed diagnostic

The companion script [latent_shortcut_sanity.py](../04-hierarchical-representations/context-shortcuts/latent_shortcut_sanity.py) uses NumPy and scikit-learn to generate two-loop glyphs and compare classifiers under correlated, swapped, and balanced image/context conditions. It intentionally trains no VAE. It validates the benchmark's ambiguity and exposes an orientation shortcut before a more expensive generative experiment is attempted.

The structured context cue and target are supplied. A successful context classifier shows use of that cue, not mathematical understanding. Numerical results and runtime are in [shortcut_results.json](../04-hierarchical-representations/context-shortcuts/shortcut_results.json).

Executed with seeds 41, 42, and 43, using 400 training styles and 160 held-out styles per run. Every run produced the same accuracies:

| Classifier and condition | Accuracy |
| --- | --- |
| Image classifier trained on correlated pose/meaning; matching test distribution | 100% |
| Same classifier; orientation/meaning relationship reversed | 0% |
| Same classifier; balanced identical-image opposite-target pairs | 50% |
| Image classifier trained on balanced data; balanced test | 50% |
| Image plus supplied context classifier trained on balanced data; balanced test | 100% |

Each run completed in about 0.15 seconds in this workspace. The 50% image-only bound is guaranteed by the test construction: every image occurs twice with opposite targets. The perfect context result is intentionally an easy control. These values are not performance claims about the proposed latent architecture.

## Research foundations

- Locatello et al., **Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations**, ICML 2019: https://proceedings.mlr.press/v97/locatello19a.html . General disentanglement is not identifiable without assumptions about model and data. This motivates explicit assumptions, rather than claiming impossibility for every constrained setting.
- Locatello et al., **Weakly-Supervised Disentanglement Without Compromises**, ICML 2020: https://proceedings.mlr.press/v119/locatello20a.html . Paired observations provide useful weak supervision for factor learning under the paper's assumptions.
- Kosiorek et al., **Stacked Capsule Autoencoders**, NeurIPS 2019: https://arxiv.org/abs/1906.06818 . Models part templates, presences, poses, and higher-level composition.
- Manduchi et al., **Tree Variational Autoencoders**, NeurIPS 2023: https://arxiv.org/abs/2306.08984 . Related architecture growth for hierarchical clustering; category branching differs from reusable part composition.
- Fisher and Rao, **Recursive Neural Programs**, PNAS Nexus 2023: https://doi.org/10.1093/pnasnexus/pgad337 . Related differentiable recursive part-whole generative modeling.

The design here combines established ingredients. Its particular candidate-selection and shared-graph growth scheme is a hypothesis to evaluate, not a novelty claim or an established result from these sources.
