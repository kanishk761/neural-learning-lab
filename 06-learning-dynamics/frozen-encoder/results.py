from experiment import *
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
def load_p(m,s):
    with np.load(f'{m}_{s}.npz') as f:return [f[k+str(j)] for j in range(1,5) for k in ['W','b']]
x,ids=read_ones(Path(sys.argv[1]),'test')
examples=np.array([540,3944,5316,3665,306,777,1634,1758,5734,1346])
avg=np.load('mean.npy')
rows=list(csv.DictReader(open('scores.csv')))
for mode in ['frozen','joint']:
    mm=[]
    for s in SEEDS:
        p=load_p(mode,s)
        z=encode(x,p)
        out=decode(z,p)
        chk=np.load(f'{mode}_{s}_codes.npz')
        assert np.array_equal(ids,chk['indices']) and np.array_equal(z,chk['final'])
        if mode=='frozen':
            assert np.array_equal(z,chk['start'])
            assert all(np.array_equal(a,b) for a,b in zip(p[:4],init(np.random.default_rng(s),2)))
        err=mse(out,x)
        assert abs(err-float(next(r['test_MSE'] for r in rows if r['mode']==mode and int(r['seed'])==s and int(r['epoch'])==16)))<1e-7
        mm.append(err)
        print(mode,s,err, 'shuffled',mse(out[np.random.default_rng(53).permutation(len(x))],x))
    print(mode,'mean',np.mean(mm),'reduction',1-np.mean(mm)/mse(x,avg))
def reconstruct(p):
    return decode(encode(x,p),p)[examples]
batch=[x[examples],reconstruct(init(np.random.default_rng(42),2)),reconstruct(load_p('frozen',42)),reconstruct(load_p('joint',42))]
np.savez_compressed('samples.npz',ids=ids[examples],original=batch[0],initial=batch[1],frozen=batch[2],joint=batch[3])
W,H=13.2,6.1
fig=plt.figure(figsize=(W,H),facecolor='white')
ink='#112f45';muted='#476176';teal='#00796d'
def txt(x,y,t,sz,col=ink,w='normal'):
    fig.text(x/W,1-y/H,t,fontsize=sz,va='center',weight=w,color=col)
txt(.23,.42,'What can a decoder recover from two fixed numbers?',22,ink,'bold')
txt(.23,.88,'EMNIST digit 1   /   Each column follows one unseen image   /   Random seed 42',13,muted)
for j,imgs in enumerate(batch):
    cy=1.72+1.1*j
    if j==2:
        fig.add_artist(Rectangle((.01,1-(cy+.54)/H),.98,1.08/H,fc='#e1f5f0',ec='none',transform=fig.transFigure,zorder=-1))
    txt(.25,cy-.14,['Test input','Before training','Decoder only','Joint training'][j],15,teal if j==2 else ink,'bold')
    txt(.25,cy+.18,['Original handwriting','Both parts random','Encoder frozen','Both parts updated'][j],11,muted)
    for k,im in enumerate(imgs):
        ax=fig.add_axes([(2.68+k*1.03)/W,1-(cy+.48)/H,.96/W,.96/H])
        ax.imshow(im.reshape(28,28),interpolation='nearest',cmap='gray',vmin=0,vmax=1)
        ax.axis('off')
txt(.23,5.83,'Both training runs started with identical weights and used the same batches for 16 epochs.',12,muted)
fig.savefig('emnist_frozen_encoder.png',dpi=175)
