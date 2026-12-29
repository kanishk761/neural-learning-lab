"""Shared Gaussian VAEs. Run python train.py [workers] after prepare.py."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from pathlib import Path
from scipy.special import expit
import sys, time
from concurrent.futures import ProcessPoolExecutor
D,H,Z=784,192,24
KINDS=['vae','beta','add','linear']
SEEDS=[11,22,33,44,55]
EPOCHS=32
B=8
F=np.float32
def init(rng):
    def w(n,m,s=1.41):return (rng.normal(size=(n,m))*s/np.sqrt(n)).astype(F)
    return dict(W=w(D,H),b=np.zeros(H,F),Q=w(H,2*Z,.65),q=np.zeros(2*Z,F),
                U=w(Z,H),c=np.zeros(H,F),V=w(H,D,.8),d=np.full(D,-2.,F),
                offset=np.zeros((3,1,Z),F),M=np.stack([np.eye(Z,dtype=F)]*3))
def relu(a):return np.maximum(a,0.1*a)
def der(a):return np.where(a>0,F(1),F(.1))
def encode(p,x):
    h=relu(x@p['W']+p['b'])
    return np.split(h@p['Q']+p['q'],2,axis=-1)
def decode(p,z):
    return expit(relu(z@p['U']+p['c'])@p['V']+p['d'])
def loss(p,x,eps,kind,beta,check=False):
    """One batch contains all 15 training views of each of B sets of six samples.
    BCE and KL summed over dimensions, averaged over observations. Analytic gradients.
    """
    n=len(x)
    h=relu(x@p['W']+p['b'])
    mu,lv=np.split(h@p['Q']+p['q'],2,axis=1)
    noise=eps*np.exp(lv*.5)
    z=mu+noise
    g={}
    paired=kind in ('add','linear')
    if paired:
        idx=np.arange(n).reshape(-1,15)[:,:12].reshape(-1,4)
        src=mu[idx[:,0]]
        target=idx[:,1:].T
        pred=src+p['offset'] if kind=='add' else src@p['M']
        delta=pred-mu[target]
        z=np.vstack([z,pred.reshape(-1,Z)])
    j=relu(z@p['U']+p['c'])
    logits=j@p['V']+p['d']
    err=expit(logits)
    err[:n]=(err[:n]-x)/n
    if paired:
        err[n:]=(err[n:]-x[target.ravel()])/target.size
    if check:
        def bce(a,b):return (np.logaddexp(0,a)-a*b).sum()/len(a)
        val=bce(logits[:n],x)+.5*beta*(mu**2+np.exp(lv)-1-lv).sum()/n
        if paired:val+=bce(logits[n:],x[target.ravel()])+.5*(delta**2).sum()/target.size
    g['V']=j.T@err
    g['d']=err.sum(0)
    dj=(err@p['V'].T)*der(j)
    g['U']=z.T@dj
    g['c']=dj.sum(0)
    dz=dj@p['U'].T
    dm=dz[:n]+beta*mu/n
    dl=.5*(dz[:n]*noise+beta*np.expm1(lv)/n)
    if paired:
        dd=delta/target.size
        dp=dz[n:].reshape(delta.shape)+dd
        dm[target]-=dd
        if kind=='add':
            g['offset']=dp.sum(1,keepdims=True)
            dm[idx[:,0]]+=dp.sum(0)
        else:
            g['M']=src.T@dp
            dm[idx[:,0]]+=(dp@p['M'].transpose(0,2,1)).sum(0)
    dq=np.hstack([dm,dl])
    g['Q']=h.T@dq
    g['q']=dq.sum(0)
    dh=(dq@p['Q'].T)*der(h)
    g['W']=x.T@dh
    g['b']=dh.sum(0)
    return (val,g) if check else g
def gradcheck():
    rng=np.random.default_rng(8)
    p={k:v.astype(float) for k,v in init(rng).items()}
    x=rng.random((15,D))
    eps=rng.normal(size=(15,Z))
    for kind in KINDS:
        def run():return loss(p,x,eps,kind,4 if kind=='beta' else 1,True)
        val,g=run()
        for k in g:
            d=rng.normal(size=p[k].shape)
            d/=np.linalg.norm(d)
            v=p[k]
            t=1e-5
            p[k]=v+t*d
            a=run()[0]
            p[k]=v-t*d
            b=run()[0]
            p[k]=v
            assert np.isclose((a-b)/(2*t),(d*g[k]).sum(),rtol=1e-4,atol=1e-5),(kind,k,(a-b)/(2*t),(d*g[k]).sum())
    print('All directional gradient checks passed.',flush=True)
def train(job):
    seed,kind=job
    start=time.time()
    data=np.load('train.npz')['images'].astype(F)/255
    rng=np.random.default_rng(seed)
    p=init(rng)
    state={k:(np.zeros_like(v),np.zeros_like(v)) for k,v in p.items()}
    t=0
    for epoch in range(EPOCHS):
        lr=.0015*(.15+.85*.5*(1+np.cos(np.pi*epoch/EPOCHS)))
        beta=(4. if kind=='beta' else 1.)*min(1.,(epoch+1)/5)
        for ix in rng.permutation(len(data)).reshape(-1,B):
            t+=1
            x=data[ix].reshape(-1,D)
            eps=rng.standard_normal((len(x),Z),dtype=F)
            g=loss(p,x,eps,kind,beta)
            rate=F(lr*np.sqrt(1-.999**t)/(1-.9**t))
            for k,a in g.items():
                m,v=state[k]
                m*=.9
                m+=.1*a
                v*=.999
                v+=.001*(a*a)
                p[k]-=rate*m/(np.sqrt(v)+1e-8)
        if epoch in (0,7,15,31):
            val,_=loss(p,x,eps,kind,beta,True)
            print(seed,kind,epoch+1,round(float(val),2),round(time.time()-start,1),flush=True)
            assert np.isfinite(val)
    # Post-hoc Word2Vec offsets from the training pairs for frozen baseline encoders.
    if kind in ['vae','beta']:
        means=encode(p,data[:,:12].reshape(-1,D))[0].reshape(-1,4,Z)
        p['offset'][:,0]=(means[:,1:]-means[:,:1]).mean(0)
    np.savez(f'weights/{kind}_{seed}.npz',**p)
if __name__=='__main__':
    gradcheck()
    Path('weights').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 4) as pool:
        list(pool.map(train,[(s,k) for s in SEEDS for k in KINDS]))
