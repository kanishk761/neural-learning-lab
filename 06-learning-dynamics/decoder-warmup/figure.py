from train import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
s=np.load(ROOT/'test_codes.npz')
examples=np.load(ROOT/'examples.npz')
colors=['#15699a','#de722a','#098463','#8247b3','#cb3e73']
ink='#172f47'
fig=plt.figure(figsize=(13,10),facecolor='white')
fig.text(.04,.944,'How the 2D codes change during training',color=ink,size=22,weight='bold')
fig.text(.04,.899,'Run 42   /   Each dot is a held-out image. Crosses mark the five original targets. Each panel uses its own axis limits.',color='#446075',size=12)
fig.legend([Line2D([],[],marker='o',color=c,lw=0,markersize=8) for c in colors],['Zero (0)','1','2','8','Letter O'],loc='upper center',bbox_to_anchor=(.5,.889),ncol=5,frameon=False,fontsize=12,handletextpad=.2)
order=np.random.default_rng(400).permutation(len(s['labels']))
cl=np.array(colors)[np.searchsorted(IDS,s['labels'][order])]
for i,(name,key) in enumerate([('Pretrained encoder','seeded_42_0'),('Joint training','seeded_42_16'),('Decoder warm-up, then joint','warm_42_16')]):
    ax=fig.add_axes([.063+.322*i,.505,.257,.275])
    z=s[key][order]
    ax.scatter(z[:,0],z[:,1],c=cl,s=1.75,alpha=.4,edgecolors='none')
    ax.scatter(*TARGETS.T,s=50,c=ink,marker='X',edgecolors='white',linewidths=.8)
    ax.set_title(name,fontsize=13,color=ink,weight='bold',pad=10)
    ax.set_xlabel('z₁',fontsize=12)
    ax.set_ylabel('z₂',fontsize=12)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(labelsize=9)
fig.text(.04,.402,'Reconstruction on the same test examples',color=ink,size=16,weight='bold')
for j,label in enumerate(['Zero (0)','One (1)','Two (2)','Eight (8)','Letter O']):
    fig.text(.282+j*.153,.36,label,ha='center',size=11,color=ink,weight='bold')
for i,(label,key) in enumerate([('Original','original'),('Joint training','seeded_42_16'),('Decoder warm-up','warm_42_16'),('No pretraining','control_42_16')]):
    top=.346-i*.082
    fig.text(.04,top-.037,label,size=12,color=ink,weight='bold',va='center')
    for j,im in enumerate(examples[key]):
        ax=fig.add_axes([.221+j//2*.153+j%2*.065,top-.075,.0577,.075])
        ax.imshow(im.reshape(28,28),vmin=0,vmax=1,cmap='gray',interpolation='nearest')
        ax.axis('off')
fig.savefig(ROOT/'latent_maps.png',dpi=160)
