"""Train or evaluate one width of the EMNIST ByClass autoencoder sweep."""
import argparse
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
import gzip, struct, string
import numpy as np

DIMS = (32,16,8,4,2,1)
SEED, BATCH, EPOCHS, TRAIN_SIZE = 42, 512, 16, 125000
NAMES = string.digits + string.ascii_uppercase + string.ascii_lowercase
ROOT = Path(__file__).resolve().parent
def weights_file(dim):
    return ROOT / f'weights_{dim}.npz'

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

def train(data,dim):
    rng=np.random.default_rng(SEED)
    p=init(rng,dim)
    # Reproduce the original 32D shuffle stream for all model widths.
    rng=np.random.default_rng(SEED)
    init(rng,32)
    first=[np.zeros_like(w) for w in p]
    second=[np.zeros_like(w) for w in p]
    step=0
    for epoch in range(1,EPOCHS+1):
        lr=.002 if epoch<=10 else (.0008 if epoch<=14 else .0003)
        order=rng.permutation(len(data))
        err=0.
        for i in range(0,len(data),BATCH):
            x=data[order[i:i+BATCH]].astype('f')/255
            h,z,g,out=forward(x,p)
            err+=float(np.square(out-x).sum())
            # Gradient of binary cross-entropy summed over pixels, averaged over examples.
            delta=(out-x)/len(x)
            dg=(delta@p[6].T)*(g>0)
            dz=dg@p[4].T
            dh=(dz@p[2].T)*(h>0)
            grads=[x.T@dh,dh.sum(0),h.T@dz,dz.sum(0),z.T@dg,dg.sum(0),g.T@delta,delta.sum(0)]
            step+=1
            for w,m,v,d in zip(p,first,second,grads):
                m*=.9
                m+=.1*d
                v*=.999
                v+=.001*d*d
                w-=lr*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
        print(f'Epoch {epoch}   online train MSE {err/data.size:.6f}',flush=True)
        np.savez(weights_file(dim),**{f'{kind}{i+1}':p[2*i+j] for i in range(4) for j,kind in enumerate(('W','b'))})
    return p

def load(dim,baseline=False):
    path=weights_file(dim)
    if baseline: path=ROOT.parent/'bottleneck-sweep'/path.name
    with np.load(path) as file:
        return [file[f'{kind}{i+1}'] for i in range(4) for kind in ('W','b')]

def mse(data,p):
    total=0.
    for i in range(0,len(data),BATCH):
        x=data[i:i+BATCH].astype('f')/255
        total+=np.square(decode(encode(x,p),p)-x).sum(dtype=np.float64)
    return total/data.size

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('dim',type=int,choices=DIMS)
    parser.add_argument('--evaluate',action='store_true')
    args=parser.parse_args()
    if not args.evaluate:
        train(selected_images(args.folder,'train')[0],args.dim)
    p=load(args.dim)
    test=selected_images(args.folder,'test')[0]
    print('Parameters',sum(w.size for w in p))
    print('Final test MSE',mse(test,p),flush=True)
