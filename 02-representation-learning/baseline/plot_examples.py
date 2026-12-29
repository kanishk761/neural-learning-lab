"""Plot the first test instance of each selected class, with fixed grayscale limits."""
from autoencoder import ROOT, NAMES, encode, decode
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

def draw(test,labels,p):
    groups=['0123456789','ABEGHMOQRX','abegikmqrt']
    ids=[np.flatnonzero(labels==NAMES.index(c))[0] for c in ''.join(groups)]
    x=test[ids].astype('f')/255
    y=decode(encode(x,p),p)
    np.savez(ROOT/'examples.npz',test_indices=ids,characters=list(''.join(groups)),inputs=x,latent=encode(x,p),outputs=y)
    fig=plt.figure(figsize=(12.4,9.2),facecolor='white')
    ink, teal, muted='#142F45','#00786F','#486076'
    def label(x,y,t,size,color,weight='normal',ha='left'):
        fig.text(x/12.4,1-y/9.2,t,fontsize=size,fontweight=weight,ha=ha,va='center',color=color)
    label(.32,.4,'EMNIST reconstructions after training',23,ink,'bold')
    label(.33,.88,'Each image passes through the same 32-number bottleneck. Labels are shown for reference.',13,muted)
    for i,group in enumerate(groups):
        y0=1.58+i*2.58
        for j,ch in enumerate(group):
            x0=2.03+j*1.01
            label(x0+.465,y0-.21,ch,13,ink,'bold','center')
            for r,a in enumerate([x,y]):
                top=y0+r*.99
                ax=fig.add_axes([x0/12.4,1-(top+.93)/9.2,.93/12.4,.93/9.2])
                ax.imshow(a[i*10+j].reshape(28,28),vmin=0,vmax=1,cmap='gray',interpolation='nearest')
                ax.axis('off')
        label(.32,y0+.45,'Original',13,ink,'bold')
        label(.32,y0+1.45,'Decoded',13,teal,'bold')
        if i<2:
            fig.add_artist(Rectangle((.32/12.4,1-(y0+2.11)/9.2),11.75/12.4,.0015,transform=fig.transFigure,color='#DFE6EA',lw=0))
    fig.savefig(ROOT/'emnist_reconstructions.png',dpi=160)
    plt.close(fig)
