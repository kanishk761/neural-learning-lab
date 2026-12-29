import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
W,H=12.38,9.28
fig=plt.figure(figsize=(W,H),facecolor='white')
ink='#102c42';teal='#006d67';blue='#214e92';sub='#496078'
def lab(x,y,s,sz=14,color=ink,b=False,align='center'):
 fig.text(x/W,1-y/H,s,fontsize=sz,ha=align,va='center',weight='bold' if b else 'normal',color=color)
def tile(x,y,a):
 ax=fig.add_axes([x/W,1-(y+.91)/H,.91/W,.91/H]);ax.imshow(a.reshape(28,28),cmap='gray',vmin=0,vmax=1,interpolation='nearest');ax.axis('off')
lab(.19,.39,'EMNIST reconstruction by latent dimension',21,ink,True,'left')
lab(.20,.88,'Same five test images in each model. The VAE decodes the posterior mean for each input.',13,sub,False,'left')
for side,(name,clr) in enumerate([('Standard autoencoder',blue),('Variational autoencoder',teal)]):
 x=1.46+5.68*side
 lab(x+2.48,1.44,name,16,clr,True)
 for k,c in enumerate(['0','1','2','8','O']):
  lab(x+k*1.01+.455,1.90,c,13,sub,True)
fig.add_artist(Rectangle((6.76/W,.017),.0014,.86-.032,transform=fig.transFigure,fc='#d7e1e6',ec='none'))
for j,d in enumerate([0,1,2,4,8,16,32]):
 y=2.15+j*.985+.115*(j>0)
 data=np.load('images_%d.npz'%(d or 1))
 lab(.15,y+.45,str(d)+'D' if d else 'Original',15 if d else 14,ink,True,'left')
 for side,model in enumerate(['ae','vae']):
  for k,a in enumerate(data[model if d else 'original'][::2]):
   tile(1.46+5.68*side+k*1.01,y,a)
 if not d:fig.add_artist(Rectangle((.15/W,1-(y+1.0)/H),.965,.002,transform=fig.transFigure,fc='#cddae1',ec='none'))
fig.savefig('emnist_reconstruction_quality.png',dpi=160)
