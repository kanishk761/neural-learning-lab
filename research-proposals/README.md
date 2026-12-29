[Neural Learning Lab](../README.md)

# Proposed experiments

These ideas have no completed result in this collection. Each row states a comparison that could change the conclusion.

| Question | First controlled test | What to measure |
| --- | --- | --- |
| Can a shared part code transfer between symbols? | Train with missing shape and pose combinations, then intervene on one part. See the [design notes](shared-structure.md). | Edit accuracy and unintended changes |
| When should a latent hierarchy grow? | Compare a fixed tree with split and merge decisions based on held-out error at equal capacity. | Generalization, node count and seed stability |
| Can verifiable rewards help during pretraining? | Interleave a small number of checked arithmetic rollouts with next-token training. Compare with next-token training and a later reward phase at matched total compute, including generation and verification. | Unseen-template accuracy, language loss and total compute |
| Can a teacher shortlist reduce training cost? | Compare full vocabulary training with four teacher candidates plus periodic full checks. Include teacher inference in the cost. | Rare-token recall, missed target rate and runtime |
| Does an efficiency penalty reduce real work? | Compare activation penalties with structured pruning and a smaller dense network at equal validation quality. | Measured latency, memory and accuracy |
| Can reused parts limit forgetting? | Add new character families sequentially with and without replay at fixed memory. | Old-class retention and new-class learning curves |
| Can character information survive token composition? | Compare learned subword embeddings with a character-aware encoder on unseen spellings. | Character counting and spelling under paraphrase |
| Which mathematical primitives generalize? | Extend the [multiplication study](../01-neural-network-fundamentals/learning-multiplication/) to mixtures of operations without revealing the target family. | Extrapolation error at matched compute |
