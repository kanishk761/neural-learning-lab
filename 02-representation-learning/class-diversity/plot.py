"""Redraw comparisons from the stored outputs. No EMNIST download needed."""
from autoencoder import *
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
with (ROOT/'metrics.csv').open() as f:
    metrics={int(r['dimensions']):r for r in csv.DictReader(f) if r['class']=='all'}
s=np.load(ROOT/'examples.npz')
ink='#102d46'
muted='#4c647a'
teal='#007466'
amber='#914e14'
W=13.8
def text(x,y,msg,size=14,color=ink,bold=False,ha='left'):
    fig.text(x/W,1-y/H,msg,size=size,weight='bold' if bold else 'normal',color=color,ha=ha,va='center')
def box(x,y,w,h,c):
    fig.add_artist(Rectangle((x/W,1-(y+h)/H),w/W,h/H,fc=c,ec='none',transform=fig.transFigure))
def strip(y,key):
    for j,im in enumerate(s[key]):
        x=1.87+j*.98+(j//2)*.15
        ax=fig.add_axes((x/W,1-(y+.91)/H,.91/W,.91/H))
        ax.imshow(im.reshape(28,28),vmin=0,vmax=1,cmap='gray',interpolation='nearest')
        ax.axis('off')
def header(title,subtitle):
    text(.24,.37,title,22,ink,True)
    text(.25,.86,subtitle,13,muted)
    text(.24,1.38,'Model',13,muted,True)
    text(13.04,1.38,'Test MSE',13,muted,True,'center')
    for j,lab in enumerate(['Zero (0)','One (1)','Two (2)','Eight (8)','Letter O']):
        text(2.815+j*2.11,1.38,lab,13,ink,True,'center')
    text(.24,2.12,'Original',14,ink,True)
    strip(1.67,'inputs')
    box(.24,2.69,13.28,.014,'#cddce2')
def row(y,d,old=False,detail=False):
    col=amber if old else teal
    text(.24,y+.45,('62 classes' if old else '5 classes') if detail else str(d)+'D',14 if detail else 16,col,True)
    strip(y,('out_old_' if old else 'out_new_')+str(d))
    score=float(metrics[d]['mse_trained_62' if old else 'mse_trained_5'])
    text(13.04,y+.45,f'{score:.5f}',14,col,True,'center')
H=10.38
fig=plt.figure(figsize=(W,H),facecolor='white')
header('EMNIST reconstructions with five training classes','Each pair shows the first two test images of that class. All scores use the same 27,766 test images.')
for i,d in enumerate(DIMS): row(2.81+i*.985,d)
box(.24,8.78,13.28,.014,'#cddce2')
row(8.91,1,old=True)
text(.24,9.66,'62 classes',11,amber,True)
text(.24,10.10,'The last row shows the original 1D model trained on all 62 classes. The six rows above it use only the five classes shown.',12,muted)
fig.savefig(ROOT/'emnist_five_classes.png',dpi=155)
plt.close(fig)
H=15.69
fig=plt.figure(figsize=(W,H),facecolor='white')
header('EMNIST reconstructions by training set','Compare each pair of rows at the same latent dimension. Lower test MSE indicates closer pixel reconstructions.')
for i,d in enumerate(DIMS):
    y=2.8+i*2.14
    for j,old in enumerate((True,False)):
        row(y+j*.985,d,old,True)
        text(.24,y+j*.985+.17,f'{d}D',11,muted,True)
    if i!=5:box(.24,y+2.01,13.28,.014,'#cddce2')
fig.savefig(ROOT/'paired_comparison.png',dpi=145)
plt.close(fig)
