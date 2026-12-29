"""One 2D vector per class as a regression target, then reconstruction only."""
import argparse
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
import gzip, struct, string
import numpy as np

SEEDS = (42,606,919)
ANGLES=2*np.pi*np.arange(5)/5
TARGETS=(2*np.stack((np.cos(ANGLES),np.sin(ANGLES)),1)).astype(np.float32)
PRE=12
SEED, BATCH, EPOCHS, TRAIN_SIZE = 42, 512, 16, 125000
NAMES = string.digits + string.ascii_uppercase + string.ascii_lowercase
ROOT = Path(__file__).resolve().parent


def images(folder, split, count=None):
    with gzip.open(folder / f'emnist-byclass-{split}-images-idx3-ubyte.gz') as f:
        magic, n, h, w = struct.unpack('>4I', f.read(16))
        assert (magic,h,w)==(2051,28,28)
        if count is None: count=n
        assert count<=n
        raw = np.frombuffer(f.read(count*784), np.uint8)
    # The file stores columns first. Put each image upright.
    return raw.reshape(count,28,28).transpose(0,2,1).copy().reshape(count,784)

def labels(folder, split):
    with gzip.open(folder / f'emnist-byclass-{split}-labels-idx1-ubyte.gz') as f:
        magic,n=struct.unpack('>2I', f.read(8))
        y=np.frombuffer(f.read(),np.uint8)
    assert magic==2049 and len(y)==n
    return y

CHARS = '0128O'
IDS = [NAMES.index(c) for c in CHARS]

def selected_indices(folder,split):
    y=labels(folder,split)
    ids=np.flatnonzero(np.isin(y,IDS))
    if split=='train':
        ids=ids[:TRAIN_SIZE]
        assert len(ids)==TRAIN_SIZE
    return ids, y[ids]

def selected_images(folder,split):
    ids,y=selected_indices(folder,split)
    return images(folder,split,int(ids[-1])+1)[ids],y,ids

def init(rng, dim):
    WIDTHS=(784,128,dim,128,784)
    params=[]
    for i,j in zip(WIDTHS, WIDTHS[1:]):
        w=rng.standard_normal((i,j),dtype=np.float32)*np.float32((2/i)**.5)
        params.extend([w,np.zeros(j,np.float32)])
    return params

def encode(x, p):
    """Input is a batch of flattened images scaled to [0,1]."""
    return np.maximum(x@p[0]+p[1],0)@p[2]+p[3]

def decode(z, p):
    logits=np.maximum(z@p[4]+p[5],0)@p[6]+p[7]
    return 1/(1+np.exp(-np.clip(logits,-80,80)))

def forward(x,p):
    h=np.maximum(x@p[0]+p[1],0)
    z=h@p[2]+p[3]
    g=np.maximum(z@p[4]+p[5],0)
    logits=g@p[6]+p[7]
    return h,z,g,1/(1+np.exp(-np.clip(logits,-80,80)))

def optimizer(params):
    first=[np.zeros_like(w) for w in params]
    second=[np.zeros_like(w) for w in params]
    step=0
    def update(grads,lr):
        nonlocal step
        step+=1
        for w,m,v,d in zip(params,first,second,grads):
            m*=.9
            m+=.1*d
            v*=.999
            v+=.001*d*d
            w-=lr*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
    return update

def save(path,p):
    np.savez_compressed(path,**{f'{kind}{i+1}':p[2*i+j] for i in range(len(p)//2) for j,kind in enumerate(('W','b'))})

def load(path):
    with np.load(path) as f:
        return [f[f'{kind}{i+1}'] for i in range(len(f.files)//2) for kind in ('W','b')]

def pretrain(data,y,p,seed):
    targets=TARGETS[np.searchsorted(IDS,y)]
    rng=np.random.default_rng(seed+5000)
    update=optimizer(p)
    for epoch in range(1,PRE+1):
        lr=.001 if epoch<=8 else (.0004 if epoch<=10 else .00015)
        order=rng.permutation(len(data))
        loss=0.
        for i in range(0,len(data),BATCH):
            j=order[i:i+BATCH]
            x=data[j].astype('f')/255
            h=np.maximum(x@p[0]+p[1],0)
            diff=h@p[2]+p[3]-targets[j]
            loss+=float(np.square(diff).sum())
            dz=(2/len(x))*diff
            dh=(dz@p[2].T)*(h>0)
            update([x.T@dh,dh.sum(0),h.T@dz,dz.sum(0)],lr)
        print('pretrain',epoch,loss/len(data),flush=True)
    return p

def reconstruct(data,p,seed,folder,warm):
    # Exactly the same shuffle generator state for both treatments in each pair.
    rng=np.random.default_rng(seed)
    init(rng,32)
    update=optimizer(p[4:] if warm else p)
    for epoch in range(1,EPOCHS+1):
        if warm and epoch==5: update=optimizer(p)
        lr=.002 if epoch<=10 else (.0008 if epoch<=14 else .0003)
        order=rng.permutation(len(data))
        err=0.
        for i in range(0,len(data),BATCH):
            x=data[order[i:i+BATCH]].astype('f')/255
            h,z,g,out=forward(x,p)
            err+=float(np.square(out-x).sum())
            # Binary cross-entropy gradient, target is the image. No label input.
            delta=(out-x)/len(x)
            dg=(delta@p[6].T)*(g>0)
            grads=[z.T@dg,dg.sum(0),g.T@delta,delta.sum(0)]
            if not warm or epoch>4:
                dz=dg@p[4].T
                dh=(dz@p[2].T)*(h>0)
                grads=[x.T@dh,dh.sum(0),h.T@dz,dz.sum(0)]+grads
            update(grads,lr)
        print('reconstruction',epoch,err/data.size,flush=True)
        if epoch in (1,4,16): save(folder/f'epoch_{epoch}.npz',p)

def fit(job):
    from contextlib import redirect_stdout
    seed,method=job
    folder=ROOT/(method+'_'+str(seed))
    folder.mkdir(exist_ok=True)
    with open(folder/'training.log','w') as log,redirect_stdout(log):
        rng=np.random.default_rng(seed)
        def layer(i,j):
            return [rng.standard_normal((i,j),dtype=np.float32)*np.float32((2/i)**.5),np.zeros(j,np.float32)]
        p=layer(784,128)+layer(128,2)
        if method!='control':
            pretrain(data,y,p,seed)
            save(folder/'encoder.npz',p)
        # The decoder is first attached here. Its random stream is independent of pretraining.
        p+=layer(2,128)+layer(128,784)
        reconstruct(data,p,seed,folder,method=="warm")

if __name__=='__main__':
    from multiprocessing import get_context
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    data,y,idx=selected_images(args.folder,'train')
    print('train',len(data),np.bincount(y)[IDS],flush=True)
    jobs=[(seed,pre) for pre in ['seeded','warm','control'] for seed in SEEDS]
    if args.workers==1:
        for job in jobs:fit(job)
    else:
        with get_context('fork').Pool(args.workers) as pool:pool.map(fit,jobs)
