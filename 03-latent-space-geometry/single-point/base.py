"""EMNIST ByClass data and autoencoder utilities."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
import gzip, struct, string
import numpy as np

SEEDS = (42,606,919)
BATCH, EPOCHS = 512,16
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

