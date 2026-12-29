from compare import *
from scipy.stats import rankdata
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.ticker as tk
x=ae['z_new_1'].ravel()
y=base.ravel().copy()
shuffle=y.copy()
for k in np.unique(labels):
    mask=labels==k
    shuffle[mask]=rng.permutation(shuffle[mask])
keys=[1,8,2,24,0]
palette=['#23549c','#c76515','#8d4ab8','#00886b','#9c324c']
cols=np.array([palette[keys.index(v)] for v in labels])
order=np.random.default_rng(2026).permutation(len(x))
fig,axs=plt.subplots(1,2,figsize=(10.8,6.45))
fig.subplots_adjust(left=.09,right=.975,top=.79,bottom=.17,wspace=.23)
ink='#142e42'
for ax,val,title in zip(axs,[y,shuffle],['Same handwriting samples','Shuffled within each class']):
    u=100*rankdata(x)/len(x)
    v=100*rankdata(val)/len(x)
    ax.set_aspect('equal')
    ax.set_xlim(0,100);ax.set_ylim(0,100)
    ax.set_xticks([0,25,50,75,100]);ax.set_yticks([0,25,50,75,100])
    ax.scatter(u[order],v[order],c=cols[order],s=1.8,alpha=.39,lw=0,rasterized=True)
    for spine in ax.spines.values():spine.set_color('#bacad1')
    ax.tick_params(labelsize=10,length=0,pad=5,colors=ink)
    ax.set_xlabel('AE rank (percentile)',fontsize=12,color=ink,labelpad=7)
    ax.set_title(title+'   ·   ρ = %.3f'%spearmanr(x,val).statistic,fontsize=12.5,color=ink,weight='bold',pad=10)
axs[0].set_ylabel('VAE mean rank (percentile)',fontsize=12,color=ink,labelpad=7)
fig.text(.048,.916,'How much of the 1D ordering comes from character class?',weight='bold',color=ink,size=18)
fig.text(.048,.854,'Each dot represents one of 27,766 test images. On the right, each VAE value is reassigned within its class.',color='#465e72',size=12)
fig.legend([Line2D([],[],marker='o',color=c,lw=0,markersize=8) for c in palette],['1','8','2','Letter O','Zero (0)'],loc='lower center',bbox_to_anchor=(.5,.005),ncol=5,frameon=False,fontsize=12,handletextpad=.15)
fig.savefig('emnist_rank_shuffle.png',dpi=160)
