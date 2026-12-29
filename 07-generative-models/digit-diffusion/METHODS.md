# EMNIST eights
Run from this directory with Python 3.12 and NumPy, Pillow and Matplotlib installed.

    python diffusion.py --seed 42
    python plot.py "$EMNIST"

The first command loads weights.npz and writes samples.png and trajectory.npy (81 frames including initial noise, 16 samples, 14 × 14 pixels). Change the seed to generate a new batch. The second command makes eights.png with the first 12 outputs and six real examples from the local training split.

To retrain, in a separate copy, run

    python diffusion.py --train /path/to/emnist --seed 42

Use the four original gzip EMNIST ByClass IDX train/test files named emnist-byclass-{train,test}-{images-idx3,labels-idx1}-ubyte.gz. Training overwrites the checkpoint. Training RNG seed is 18. The training log starts with train and test counts, then parameter count, then update and held-out clean image MSE in [-1,1] using fixed corruption draws and averaged weights.

The network uses three 256-unit SiLU hidden layers with sinusoidal time features. The cosine forward process mixes the clean image and independent standard Gaussian noise. The target is the clean image with uniform time sampling. The sampler starts at zero signal and uses 80 stochastic posterior steps. The last estimate in the chart is the final sample. Display clips values to [-1,1]. The first row shows actual sampler states. The second row shows predictions based on those states. Reference images are for comparison only. This small experiment does not measure novelty or classification accuracy.
