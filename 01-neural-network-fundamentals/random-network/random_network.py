"""Run with Python, NumPy and Matplotlib. Try a different SEED to redraw."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

SEED = 19
rng = np.random.default_rng(SEED)

# Each column of W contains the incoming weights for one neuron.
def layer(n_in, n_out):
    return rng.normal(size=(n_in, n_out)), rng.normal(size=n_out)

W1, b1 = layer(1, 2)
W2, b2 = layer(2, 2)
W3, b3 = layer(2, 1)

def network(x):
    x = np.asarray(x, dtype=float)
    h1 = np.tanh(x[..., None] @ W1 + b1)
    h2 = np.tanh(h1 @ W2 + b2)
    return (h2 @ W3 + b3)[..., 0]

def plot():
    x = np.linspace(-5, 5, 2001)
    y = network(x)
    ink, gray, teal = '#132d43', '#486077', '#007d78'
    fig, ax = plt.subplots(figsize=(10, 5.65))
    fig.subplots_adjust(left=.105, right=.96, bottom=.155, top=.775)
    fig.text(.045, .9, 'What the network computes before training',
             color=ink, fontsize=21, weight='bold')
    fig.text(.047, .828, f'1 → 2 → 2 → 1     /     tanh hidden layers     /     Linear output     /     Random seed {SEED}',
             color=gray, fontsize=12)
    ax.set_xlim(-5.08, 5.08)
    pad = max(np.ptp(y) * .10, 1e-6)
    ax.set_ylim(y.min()-pad, y.max()+pad)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    if SEED == 19:
        ax.yaxis.set_major_locator(MultipleLocator(.1))
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.1f}'))
    ax.tick_params(length=0, colors=gray, labelsize=11, pad=7)
    ax.set_axisbelow(True)
    ax.grid(color='#e4ebf0', linewidth=.85)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if y.min() <= 0 <= y.max():
        ax.axhline(0, color='#9ab0c0', lw=1.1)
    ax.axvline(0, color='#9ab0c0', lw=1.1)
    ax.plot(x, y, color=teal, lw=3.3, solid_capstyle='round')
    if SEED == 19:
        for xi, offset in [(-3, (-5, 26)), (0, (0, 27)), (1, (0, -34)), (3, (0, 28))]:
            yi = network(xi)
            ax.scatter(xi, yi, s=72, zorder=4, color=teal, edgecolor='white', linewidth=1.7)
            ax.annotate(f'({xi}, {yi:.3f})', (xi, yi), xytext=offset,
                        textcoords='offset points', ha='center', va='center',
                        color=ink, fontsize=11, weight='bold',
                        bbox=dict(facecolor='white', edgecolor='none', pad=2),
                        arrowprops=dict(arrowstyle='-', color='#83a5aa', shrinkB=6))
    ax.set_xlabel('Input x', color=ink, fontsize=13, labelpad=10)
    ax.set_ylabel('Output f(x)', color=ink, fontsize=13, labelpad=11)
    fig.savefig(Path(__file__).with_name('random_network.png'), dpi=180)
    plt.show()

if __name__ == '__main__':
    for i, (W, b) in enumerate([(W1,b1), (W2,b2), (W3,b3)], 1):
        print(f'Layer {i} weights (columns are neurons)\n{W}\nBiases {b}')
    plot()
