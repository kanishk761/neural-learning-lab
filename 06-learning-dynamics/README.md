[Neural Learning Lab](../README.md)

# Learning dynamics

Track the first reconstruction updates and isolate the effects of warm-up, stroke shape and freezing the encoder.

### [Do scalar class targets survive reconstruction?](scalar-seeding/)

Average nearest-original-target accuracy fell from 66.4% to 11.8%. Final MSE averaged .05218 with pretraining and .05395 from a random start.

### [Can a decoder warm-up preserve class positions?](decoder-warmup/)

Final nearest-target accuracy averaged 78.98% with warm-up and 9.66% with immediate joint training. Test MSE was .03990 and .04004 respectively, versus .04059 for the random start.

### [When do the seeded clusters move?](training-trajectories/)

In the immediate joint run, the median distance from the origin fell from 1.873 to 0.598 in three batches. It reached 3.968 by batch 3,920. The initial contraction was temporary.

### [Why do handwritten ones spread so far?](stroke-interventions/)

Thickening ones reduced their mean spread from 7.03 to 4.92. Narrowing twos increased theirs from 1.59 to 2.55.

### [How useful is a frozen random encoder?](frozen-encoder/)

Test MSE averaged .02097 for the frozen random encoder, .01165 with joint learning and .03218 for the training mean image. The fixed projection still carried information about each input.

