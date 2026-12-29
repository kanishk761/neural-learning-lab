import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D
d=np.load('examples.npz')
x,r,m,s,idx=[d[k] for k in ['x','r','m','s','idx']]
ink='#152a43';slate='#516882'; light='#dee7ee'
colors=['#1261b0','#bd5015','#027868','#7846b4','#ad3161']
fig=plt.figure(figsize=(12.5,6.3))
def txt(x,y,t,size=13,c=ink,weight='normal',ha='center'):
    fig.text(x,y,t,ha=ha,va='center',fontsize=size,color=c,weight=weight)
txt(.025,.94,'What the encoder predicts for one image at a time',20,ink,'bold','left')
txt(.025,.875,'EMNIST ByClass   /   First test image per class   /   Each reconstruction uses the predicted mean.',12,slate,'normal','left')
for pos,t in zip([.06,.145,.245,.355,.435,.515,.595],['Class','Input','Decoded',r'$\mu_1$',r'$\mu_2$',r'$\sigma_1$',r'$\sigma_2$']):
    txt(pos,.776,t,13,slate,'bold')
names=['0','1','2','8','O']
for i,name in enumerate(names):
    y=.69-.134*i
    txt(.06,y,name,18,colors[i],'bold')
    for pos,arr in zip([.145,.245],[x,r]):
        a=fig.add_axes([pos-.027,y-.054,.054,.108])
        a.imshow(arr[i].reshape(28,28),vmin=0,vmax=1,cmap='Greys',interpolation='nearest')
        a.axis('off')
    for pos,val in zip([.355,.435,.515,.595],[*m[i],*s[i]]):
        txt(pos,y,f'{val:.3f}'.replace('-','−'),14)
    fig.add_artist(Line2D([.025,.638],[y+.066]*2,lw=.9,color=light,transform=fig.transFigure))
txt(.822,.777,'One ellipse per image',14,ink,'bold')
ax=fig.add_axes([.674,.126,.295,.6])
ax.set(xlim=(-3.5,3.5),ylim=(-3.5,3.5),xticks=range(-3,4),yticks=range(-3,4),aspect='equal')
ax.grid(color='#eaf0f5')
ax.set_axisbelow(True)
for sp in ax.spines.values():sp.set_color(light)
ax.tick_params(length=0,pad=5,labelsize=10,colors=slate)
ax.axhline(0,color='#aac0d0',lw=.8)
ax.axvline(0,color='#aac0d0',lw=.8)
ax.set_xlabel('$z_1$',fontsize=13,color=ink,labelpad=1)
ax.set_ylabel('$z_2$',fontsize=13,color=ink,labelpad=1)
ax.add_patch(Ellipse((0,0),4,4,fc='none',ec=slate,ls='--',lw=1.3))
ax.text(1.65,1.47,'Prior',color=slate,fontsize=11)
for n,mu,std,col in zip(names,m,s,colors):
    ax.add_patch(Ellipse(mu,*(4*std),fc=col+'36',ec=col,lw=1.6))
    ax.scatter(*mu,c=col,s=12)
    ax.text(mu[0]+2*std[0]+.11,mu[1],n,va='center',color=col,weight='bold',fontsize=13)
txt(.026,.042,'Each dot marks a mean. The radii are 2σ₁ horizontally and 2σ₂ vertically. The dashed circle shows the same contour for the prior.',11,slate,'normal','left')
fig.savefig('emnist_vae_encoder.png',dpi=175)
fig.savefig('preview.png',dpi=92)
