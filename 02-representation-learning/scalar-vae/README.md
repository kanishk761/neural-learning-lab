[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# Can a single random variable encode five characters?

A one-dimensional variational autoencoder (VAE) lets us inspect the decoder over an entire interval.

## Setup

Train on 125,000 images of 0, 1, 2, 8 and O for 16 epochs, seed 2312. The encoder predicts the mean and log variance of a Gaussian. Training samples from it and adds a unit-weight KL penalty to the standard normal prior.

## Results

Decoding the posterior mean gave 0.048739 test MSE on 27,766 images. A sweep from −2 to 2 passes through recognizable strokes and ambiguous blends.

![Scalar decoder sweep between minus two and two](decoded.png)

## Limitations

The nine evenly spaced coordinates below have different densities under the encoder. The ordering may reverse across fits.

## Next experiment

Compare the distribution of codes with the prior and repeat the traversal at empirical quantiles.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 02-representation-learning/scalar-vae
python inference.py
```

[inference.py](inference.py) · [train.py](train.py) · [result.log](result.log)
