[Neural Learning Lab](../README.md)

# Hierarchical representations

Compare shared codes with conditional decoders, then test whether pose can substitute for context.

### [Can one coordinate pair specify the whole character?](shared-vs-conditioned/)

With real handwriting, the decoder given a family label achieved the lowest MSE in this small comparison.

### [Is the model identifying meaning or following orientation?](context-shortcuts/)

The biased pixel classifier scored 100% on matching examples, 0% when the correlation reversed and 50% on balanced combinations. A supplied context bit restored 100% on the balanced test. Each seed produced the same pattern.

