[Neural Learning Lab](../README.md)

# Latent space geometry

Separate global order from local neighborhoods and probe what a decoder does with uninformative inputs.

### [Do similar latent maps preserve the same neighbors?](global-vs-local/)

The 1D models mostly agree about order, yet share under 0.5% of their nearest neighbors.

### [Why does a decoder trained at one point show patterns elsewhere?](single-point/)

At the training coordinate the average test MSE was 0.032184, close to 0.032178 for the training mean image. MSE relative to that mean rose from 0.00000579 at the trained point to 0.20424 at (−0.5, −0.5). Zeroing outgoing weights of initially inactive units lowered the latter to 0.18031.

### [Does fresh noise teach a decoder to generate diverse ones?](random-input/)

Average test MSE was 0.032228. The outputs retained only about 0.134% of the test set’s pixel variance. A near-constant mean prediction is effective under this objective.

