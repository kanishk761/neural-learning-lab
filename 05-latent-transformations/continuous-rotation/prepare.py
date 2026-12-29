"""Extract a fixed balanced subsample from the original EMNIST ByClass IDX gzip files."""
import gzip, sys, struct
from pathlib import Path
import numpy as np
from scipy.ndimage import rotate

GLYPHS='8AF6R2'
LABELS=[8,10,15,6,27,2]
def load(root,split,n):
    prefix=str(Path(root)/('emnist-byclass-'+split+'-'))
    with gzip.open(prefix+'labels-idx1-ubyte.gz','rb') as f:
        magic,count=struct.unpack('>II',f.read(8))
        labels=np.frombuffer(f.read(),np.uint8)
        assert magic==2049 and len(labels)==count
    print(split, [int((labels==k).sum()) for k in LABELS],flush=True)
    rng=np.random.default_rng(749 if split=='train' else 750)
    idx=np.stack([rng.choice(np.flatnonzero(labels==c),n,replace=False) for c in LABELS],axis=1)
    assert len(np.unique(idx))==idx.size
    with gzip.open(prefix+'images-idx3-ubyte.gz','rb') as f:
        assert struct.unpack('>4I',f.read(16))==(2051,count,28,28)
        x=np.frombuffer(f.read(),np.uint8).reshape(count,28,28)[idx].swapaxes(-1,-2).copy()
    return idx,x
def views(x):
    return np.stack([x,rotate(x,45,axes=(-2,-1),reshape=False,order=1,mode='grid-constant'),
                     np.rot90(x,1,axes=(-2,-1)),np.rot90(x,2,axes=(-2,-1))],axis=2)
if __name__=='__main__':
    ti,x=load(sys.argv[1],'train',1000)
    vi,y=load(sys.argv[1],'test',200)
    # Only 8, A, F have rotated training views. No held-out rotation made for training.
    train=np.concatenate([views(x[:,:3]).reshape(len(x),12,784),x[:,3:].reshape(len(x),3,784)],axis=1)
    test=views(y).reshape(len(y),6,4,784)
    assert not set(map(bytes,train.reshape(-1,784))) & set(map(bytes,test.reshape(-1,784)))
    np.savez_compressed('train.npz',images=train,ids=ti)
    np.savez_compressed('test.npz',images=test,ids=vi)
    print(train.shape,test.shape)
