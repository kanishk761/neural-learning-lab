# Frozen EMNIST sampler comparison
Use Python 3.12 with NumPy and Matplotlib. From the extracted directory run python compare.py and then python chart.py. No training or data needed. To repeat the optional 5-nearest-neighbor check, run python evaluate.py DIR with the original EMNIST ByClass .gz files in DIR.

All methods share 512 initial Gaussian draws (seed 42), 80 calls, identical clipped clean predictions, a cosine schedule and fixed weights. DDPM A continues the initial RNG stream. B uses seed 73 after initialization. DDIM uses eta zero and reconstructs the residual from the current state and predicted clean image. Feedback replaces the current state with the clipped prediction while decreasing time as usual. It is an experimental control.
 
Running compare.py regenerates results.npz. It contains paths (4 runs, 81 frames, first 12 starts, 196 pixels) and outputs (4 runs, 512 starts, 196 pixels). Order is DDPM A, DDPM B, DDIM, feedback. metrics.txt lists the real test eights first, followed by the same four runs. RMS spread is the square root of average pixel variance across samples in [-1,1]. Unique counts use nearest 8-bit rounding. checks.txt records repeat checks and distinct counts after clipping to the display range. Changing batch size changes the RNG stream for DDPM A.

The classifier uses 2,000 training examples per digit, evaluated on 500 test examples per digit at 14 by 14. Recognition is a rough proxy and says nothing about novelty. Distinct pixel arrays can look similar.
