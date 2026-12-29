import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np, gzip, csv, zipfile,io,sys
from scipy.special import expit
from multiprocessing import get_context
def inner(f,name):return np.load(io.BytesIO(zipfile.ZipFile(f).read(name)))
def decoder(p,z):return expit(np.maximum(z@p[4]+p[5],0)@p[6]+p[7])
def evaluate(d):
    rng=np.random.default_rng(2026+d)
    a=inner(ae,f'weights_{d}.npz')
    p=[a[f'{k}{i}'] for i in range(1,5) for k in ['W','b']]
    z=np.maximum(X@p[0]+p[1],0)@p[2]+p[3]
    if d==32: v=np.load('32-2312/weights.npz')
    elif d==1:v=inner(one,'vae_weights.npz')
    else:v=inner(geom,f'{d}-2312/weights.npz')
    q=[v[f'arr_{i}'] for i in range(8)]
    m,l=np.split(np.maximum(X@q[0]+q[1],0)@q[2]+q[3],2,axis=1)
    sd=np.exp(l*.5)
    assert m.shape==(len(X),d)
    def loss(p,z):
        return np.concatenate([np.square(decoder(p,z[i:i+512])-X[i:i+512]).mean(axis=1,dtype='d') for i in range(0,len(X),512)])
    ae_err=loss(p,z)
    vae_err=loss(q,m)
    assert abs(ae_err.mean()-original[d])<1e-7
    sampled=np.mean([loss(q,m+sd*rng.standard_normal(m.shape,dtype='f')) for _ in range(10)],axis=0)
    vals=[]
    for c in ['all',0,1,2,8,24]:
        mask=Y==c if c!='all' else np.ones(len(X),dtype=bool)
        row=[d,('O' if c==24 else c),int(mask.sum()),*[t[mask].mean() for t in [ae_err,vae_err,sampled]],(vae_err[mask]<ae_err[mask]).mean()]
        vals.append(row)
    print(vals[0],flush=True)
    np.savez(f'images_{d}.npz',original=X[chosen],ae=decoder(p,z[chosen]),vae=decoder(q,m[chosen]),ids=idx[chosen])
    return vals
if __name__=='__main__':
    folder=Path(sys.argv[1])
    ae,one,geom=sys.argv[2:5]
    original={int(r['dimensions']):float(r['mse_trained_5']) for r in csv.DictReader(io.StringIO(zipfile.ZipFile(ae).read('metrics.csv').decode())) if r['class']=='all'}
    with gzip.open(folder/'emnist-byclass-test-labels-idx1-ubyte.gz') as f:
        y=np.frombuffer(f.read(),dtype='u1',offset=8)
    idx=np.flatnonzero(np.isin(y,[0,1,2,8,24]))
    Y=y[idx]
    assert len(idx)==27766
    with gzip.open(folder/'emnist-byclass-test-images-idx3-ubyte.gz') as f:
        X=np.frombuffer(f.read(),dtype='u1',offset=16).reshape(-1,28,28)[idx].transpose(0,2,1).reshape(-1,784).astype('f')/255
    chosen=np.concatenate([np.flatnonzero(Y==c)[:2] for c in [0,1,2,8,24]])
    assert np.array_equal(X[chosen],inner(ae,'examples.npz')['inputs'])
    dims=list(map(int,sys.argv[5:]))
    with get_context('fork').Pool(min(5,len(dims))) as pool:results=pool.map(evaluate,dims)
    with open('results_'+str(dims[0])+'.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['dimensions','class','n','AE_mse','VAE_mu_mse','VAE_sample_mse_10_draws','fraction_vae_mu_wins'])
        for group in results:w.writerows(group)
