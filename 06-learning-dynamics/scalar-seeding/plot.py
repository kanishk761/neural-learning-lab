from train import *
import csv,matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

with (ROOT/'classes.csv').open() as f:
    rows=list(csv.DictReader(f))
s=np.load(ROOT/'examples.npz')
ink='#142d43'; muted='#476071'; teal='#006f68';blue='#2b5894'
W,H=13.55,8.02
fig=plt.figure(figsize=(W,H),facecolor='white')
def text(x,y,msg,size=14,color=ink,bold=False,ha='left'):
    fig.text(x/W,1-y/H,msg,fontsize=size,weight='bold' if bold else 'normal',color=color,ha=ha,va='center')
def box(x,y,w,h,c):
    fig.add_artist(Rectangle((x/W,1-(y+h)/H),w/W,h/H,fc=c,ec='none',transform=fig.transFigure,zorder=-1))
text(.22,.42,'What happens to the five starting values?',23,ink,True)
text(.23,.92,'Median encoder outputs on held-out images   /   One latent neuron   /   Run 42',14,muted)
x0=2.95
for j,c in enumerate(['Zero (0)','One (1)','Two (2)','Eight (8)','Letter O']):
    text(x0+2.1*j+.95,1.55,c,14,ink,True,'center')
for j,(title,epoch) in enumerate([('Assigned target',None),('After pretraining',0),('After 1 epoch',1),('After 16 epochs',16)]):
    top=2.10+.52*j
    if j in (0,3):box(.16,top-.25,W-.31,.50,'#edf4f7' if j==0 else '#e2f4f0')
    clr=teal if j==3 else ink
    text(.27,top,title,13.5,clr,j in (0,3))
    for i,c in enumerate(CHARS):
        if epoch is None:
            val=TARGETS[i]
        else:
            val=float(next(r for r in rows if r['seed']=='42' and r['method']=='seeded' and r['class']==c and r['reconstruction_epoch']==str(epoch))['median'])
        if abs(val)<.005:val=0
        text(x0+2.1*i+.95,top,f'{val:.2f}'.replace('-','−'),14,clr,j in (0,3),'center')
for i,(title,key,clr) in enumerate([('Original','original',ink),('With pretraining','seeded_42_16',teal),('Without pretraining','control_42_16',blue)]):
    top=4.17+1.05*i
    text(.25,top+.46,title,13.5,clr,True)
    for j,a in enumerate(s[key]):
        x=x0+j//2*2.1+(j%2)*.99
        ax=fig.add_axes([x/W,1-(top+.91)/H,.91/W,.91/H])
        ax.imshow(a.reshape(28,28),vmin=0,vmax=1,cmap='gray',interpolation='nearest')
        ax.axis('off')
text(.23,7.62,'Each pair shows the first two test images of its class. Both decoders trained for 16 epochs using reconstruction loss alone.',12,muted)
fig.savefig(ROOT/'emnist_class_seeding.png',dpi=160)
plt.close(fig)
