[Neural Learning Lab](../../README.md) / [Section index](../README.md)

# What does a network do before training?

A smoothly changing output can look like evidence of learning. How much structure already exists at initialization?

## Setup

Draw weights and biases for a 1 → 2 → 2 → 1 network with seed 19. Sweep a scalar input and plot activations without fitting a target.

## Results

The untrained network already traces a smooth nonlinear curve. Each hidden unit applies tanh to a weighted sum, so nearby inputs induce continuous changes through the layers.

![Activations through an untrained network](random_network.png)

## Limitations

One draw illustrates the effect. It gives no estimate of how often a particular shape occurs or how well it would fit real data.

## Next experiment

Repeat across seeds and activations. Measure slopes and saturation before and after fitting the same target.

## Reproduce

From the repository root, after [setting up the environment](../../REPRODUCIBILITY.md), run

```bash
cd 01-neural-network-fundamentals/random-network
python random_network.py
```

[random_network.py](random_network.py)
