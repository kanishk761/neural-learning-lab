import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
z=np.load('results.npz')['paths']
fig=plt.figure(figsize=(10,10),facecolor='#f6f7fa')
ink='#11213a'
cm=LinearSegmentedColormap.from_list('ink',[ink,'white'])
def label(x,y,s,size=13,c=ink):
    fig.text(x,y,s,fontsize=size,color=c,weight='bold',va='center')
def row(y,name,images):
    label(.035,y,name,12)
    for j,img in enumerate(images):
        ax=fig.add_axes([.215+j*.095,y-.044,.088,.088])
        ax.imshow(img.reshape(14,14),vmin=-1,vmax=1,cmap=cm,interpolation='nearest')
        ax.axis('off')
label(.035,.96,'Same noise, different ways to generate an 8',22)
label(.035,.912,'Each column starts with the same pixels across all four runs.',14,'#097468')
row(.842,'Start',z[0,0,:8])
names=['DDPM · A','DDPM · B','DDIM','Direct feedback']
for k,name in enumerate(names): row(.744-.098*k,name,z[k,-1,:8])
label(.035,.361,'How the first sample changes over 80 steps',16,'#097468')
steps=[0,1,10,20,40,60,72,80]
for j,i in enumerate(steps): label(.25+j*.095,.317,str(i),11)
for k in [0,2,3]: row(.258-[0,2,3].index(k)*.098,names[k],z[k,steps,0])
fig.savefig('samplers.png',dpi=150)
