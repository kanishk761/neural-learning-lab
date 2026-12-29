import sys
import diffusion as d
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
cmap=LinearSegmentedColormap.from_list('ink',['#0d192b','#fafbfd'])
x=np.load('trajectory.npy')
with np.load('weights.npz') as f: p=[f[key] for key in f.files]
fig,axes=plt.subplots(5,6,figsize=(10,10))
fig.subplots_adjust(.04,.035,.96,.865,wspace=.06,hspace=.32)
def tile(ax,z):
    ax.imshow(z,cmap=cmap,vmin=-1,vmax=1,interpolation='nearest')
    ax.axis('off')
def title(y,s):
    fig.text(.052,y,s,weight='bold',size=14,color='#126863')
fig.text(.052,.951,'From Gaussian noise to handwritten 8s',weight='bold',size=22,color='#0d192b')
title(.905,'Sample 5 across 80 reverse steps')
for j,i in enumerate([0,20,40,60,72,80]):
    tile(axes[0,j],x[i,4])
    axes[0,j].set_title(f'Step {i}',size=11)
    est=d.forward(p,x[i,4:5].reshape(1,-1),np.array([[1-i/80]],'f'))[0] if i<80 else x[i,4]
    tile(axes[1,j],est.reshape(14,14))
title(.699,'Model’s estimate of the final image at each step')
title(.525,'First 12 outputs from the same batch')
for a,z in zip(axes[2:4].flat,x[-1]): tile(a,z)
title(.178,'First 6 training examples for comparison')
for a,z in zip(axes[4],d.dataset(sys.argv[1], 'train')[:6].reshape(-1,14,14)): tile(a,z)
fig.savefig('eights.png',dpi=145)
