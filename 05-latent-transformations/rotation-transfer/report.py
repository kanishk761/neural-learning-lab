from evaluate import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager
from matplotlib import rcParams
import csv
rcParams['font.family']='DejaVu Sans'
rcParams['axes.unicode_minus']=False
models=['vae','beta','add','ridge','linear']
test=np.load('test.npz')['images'].astype(F)/255
def summary():
    rows=list(csv.DictReader(open('per_seed.csv')))
    cols=['iou','mse','pose','recognition','both','upright_iou','twice90_iou']
    def values(k,s):
        records=[r for r in rows if r['model']==k and r['split']==s]
        assert len(records)==(5 if k in models else 1)
        return np.array([[float(r[y]) for y in cols] for r in records])
    print(cols)
    with open('summary.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['model','split','stat']+cols)
        for k in ['identity','target']+models:
            for s in ['seen','held']:
                a=values(k,s)
                print(k,s,a.mean(0).round(4),a.std(0,ddof=int(len(a)>1)).round(4))
                w.writerow([k,s,'mean',*a.mean(0)])
                if len(a)>1:w.writerow([k,s,'sd',*a.std(0,ddof=1)])
    with open('by_glyph_angle.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['model','glyph','angle','iou','pose','recognition','both'])
        for k in models:
            out=[]
            for seed in SEEDS:
                with np.load(f'pred/{k}_{seed}.npz') as r:
                    out.append(np.stack([r[m] for m in ['iou','pose','recognition','both']],-1))
            result=np.mean(out,axis=(0,1))
            print(k,'held by angle',result[3:].mean(0).round(3),'by glyph',result[3:].mean(1).round(3))
            for g,c in enumerate(GLYPHS):
                for i,ang in enumerate(ANGLES):
                    w.writerow([k,c,ang,*result[g,i]])
def gallery(sample=0,seed=11):
    def put(x,y,s,size,weight='normal',ha='left',color='#152944'):
        fig.text(x,y,s,fontsize=size,fontweight=weight,ha=ha,va='center',color=color)
    fig=plt.figure(figsize=(10.8,13),facecolor='#f7f9fc')
    teal='#00786e'
    put(.049,.96,'EMNIST  /  ROTATION TRANSFER',12,'bold',color=teal)
    put(.049,.918,'Can the model rotate unseen handwriting?',23,'bold')
    put(.049,.88,'Only 8, A and F appeared at multiple angles in training. Each row starts from an upright test image.',11.5)
    xs=np.linspace(.17,.918,7)
    heads=['Input','Target','VAE','β-VAE','Additive','Frozen VAE','Joint VAE']
    sub=['Upright','True turn','+ offset','+ offset','Trained','+ matrix','+ matrix']
    for i,(h,s) in enumerate(zip(heads,sub)):
        col=teal if i in [1,6] else '#152944'
        put(xs[i],.837,h,12,'bold','center',col)
        put(xs[i],.817,s,10,'normal','center',col)
    predictions=[np.load(f'pred/{k}_{seed}.npz')['pred'][sample] for k in models]
    for row in range(9):
        g=row//3+3
        a=row%3
        y=.766-row*.077-(row//3)*.016
        put(.108,y,str(ANGLES[a])+'°',13,'bold','right')
        for i,im in enumerate([test[sample,g,0],test[sample,g,a+1]]+[p[g,a] for p in predictions]):
            ax=fig.add_axes([xs[i]-.046,y-.035,.092,.070])
            cm=LinearSegmentedColormap.from_list('ink',['#f7f9fc',teal if i in (1,6) else '#13243a'])
            ax.imshow(im.reshape(28,28),vmin=0,vmax=1,interpolation='nearest',cmap=cm)
            ax.set_axis_off()
        if row in [2,5]:
            fig.add_artist(plt.Line2D([.05,.966],[y-.046]*2,color='#d5dfe7',linewidth=1.3))
    put(.049,.054,f'Counterclockwise turns   /   Test draw {sample+1} for each character   /   Seed {seed}   /   Decoder probabilities',10.8,color='#405569')
    put(.049,.032,'The frozen and joint models use matrices learned from 8, A and F. The target is shown for comparison only.',10.5,color='#405569')
    fig.savefig('emnist-rotations.png',dpi=160)
    plt.close(fig)
if __name__=='__main__':
    summary()
    gallery()
