import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
d=np.load('examples_42.npz')
ref=np.load('../../06-learning-dynamics/frozen-encoder/samples.npz')
assert np.array_equal(ref['ids'],d['ids'])
W,H=13.1,6.09
fig=plt.figure(figsize=(W,H),facecolor='white')
ink='#112f45';muted='#476176';teal='#00796d'
def txt(x,y,t,sz,col=ink,w='normal',align='left'):
    fig.text(x/W,1-y/H,t,fontsize=sz,va='center',ha=align,weight=w,color=col)
def pic(x,y,size,im):
    ax=fig.add_axes([x/W,1-(y+size/2)/H,size/W,size/H])
    ax.imshow(im.reshape(28,28),interpolation='nearest',vmin=0,vmax=1,cmap='gray')
    ax.axis('off')
txt(.23,.39,'Fresh noise produces nearly the same 1 every time',22,ink,'bold')
txt(.23,.87,'Eight unseen EMNIST examples   /   Seed 42   /   Each column uses a different pair of random numbers',12.6,muted)
for j,imgs in enumerate([d['targets'],ref['frozen'],d['outputs'][0],d['outputs'][-1]]):
    y=1.69+j*1.085
    if j==3:
        fig.add_artist(Rectangle((.014,1-(y+.54)/H),.8,1.08/H,fc='#e1f5f0',ec='none',transform=fig.transFigure,zorder=-1))
    txt(.29,y-.14,['Test target','Frozen encoder','Noise at start','Noise at epoch 16'][j],14,teal if j==3 else ink,'bold')
    txt(.29,y+.18,['Real handwriting','Image supplied','Untrained decoder','Trained decoder'][j],11.5,muted)
    for i,im in enumerate(imgs[:8]):pic(2.58+i*1.01,y,.947,im)
fig.add_artist(Rectangle((10.87/W,1-5.48/H),2.06/W,4.30/H,fc='#f1f5f8',ec='none',transform=fig.transFigure,zorder=-1))
txt(11.9,1.71,'Training mean',13.6,ink,'bold','center')
pic(10.99,2.92,1.82,d['mean'])
for j,line in enumerate(['Average of all','38,374 training','images']):txt(11.9,4.33+j*.30,line,11.6,muted,'normal','center')
txt(.23,5.82,'Only the frozen encoder saw the test image. The two noise rows use the same test vectors before and after training.',11.3,muted)
fig.savefig('emnist_noise_decoder.png',dpi=180)
