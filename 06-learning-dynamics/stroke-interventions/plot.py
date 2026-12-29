from shape_test import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
rows=list(csv.DictReader(open('metrics.csv')))
imgs=np.load('examples.npz')
W,H=11.65,6.45
fig=plt.figure(figsize=(W,H),facecolor='white')
ink='#102e43';muted='#405b70';orig='#43719c';mod='#008579'
def text(x,y,t,size=13,col=ink,b=False,al='left'):
    fig.text(x/W,1-y/H,t,fontsize=size,color=col,weight='bold' if b else 'normal',ha=al,va='center')
def box(x,y,w,h,color):
    fig.add_artist(Rectangle((x/W,1-(y+h)/H),w/W,h/H,fc=color,ec='none',transform=fig.transFigure))
text(.2,.38,'How stroke shape affects the spread of latent codes',20,ink,True)
text(.21,.86,'Random-start 2D autoencoders  /  Mean of 3 training runs  /  Higher values mean more spread',12.5,muted)
text(.21,1.46,'Input',13,ink,True)
text(2.35,1.46,'Test examples',13,ink,True)
text(5.08,1.46,'Ink coverage',13,ink,True)
text(6.96,1.46,'Spread around class center',13,ink,True)
for j,(name,k,label) in enumerate([('control',1,'Original 1'),('wider_1',1,'Thicker 1'),('control',2,'Original 2'),('narrower_2',2,'Narrower 2')]):
    m=[r for r in rows if r['label']==str(k) and r['method']==name]
    avg=lambda key:np.mean([float(r[key]) for r in m])
    print(label,avg('ink'),avg('spread'))
    y=2.18+1.01*j+(j>1)*.18
    text(.21,y,label,14,ink,True)
    for i,im in enumerate(imgs[f'{name}_{k}'][:3]):
        ax=fig.add_axes([(2.34+.84*i)/W,1-(y+.38)/H,.76/W,.76/H]);ax.imshow(im.reshape(28,28),cmap='gray',vmin=0,vmax=1,interpolation='nearest');ax.axis('off')
    text(5.79,y,f"{avg('ink'):.1%}",14,ink,False,'center')
    length=avg('spread')*.51
    box(6.96,y-.14,length,.28,orig if name=='control' else mod)
    text(7.1+length,y,f"{avg('spread'):.2f}",14,ink,True)
box(.2,3.78,11.2,.015,'#e3e9ef')
text(.21,6.15,'Ink coverage is mean pixel brightness. Each retraining experiment changes only the digit shown.',12,muted)
fig.savefig('emnist_stroke_spread.png',dpi=165)
