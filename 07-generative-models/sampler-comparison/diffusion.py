"""Small pixel diffusion experiment. Requires NumPy. Run with --train DIR or --seed 42."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import argparse, gzip
from pathlib import Path

def dataset(root,split):
    stem=str(Path(root)/('emnist-byclass-'+split))
    with gzip.open(stem+'-labels-idx1-ubyte.gz') as f:
        y=np.frombuffer(f.read(),np.uint8,offset=8)
    blocks=[]
    with gzip.open(stem+'-images-idx3-ubyte.gz') as f:
        f.read(16)
        for i in range(0,len(y),10000):
            x=np.frombuffer(f.read(7840000),np.uint8).reshape(-1,28,28)
            blocks.append(x[y[i:i+10000]==8])
    x=np.concatenate(blocks).transpose(0,2,1)
    return x.reshape(-1,14,2,14,2).mean((2,4),dtype='f').reshape(-1,196)/127.5-1

def forward(p,x,t):
    phase=t*np.arange(1,17,dtype='f')*np.pi
    h=np.hstack([x,np.sin(phase),np.cos(phase)])
    cache=[]
    for j in range(0,len(p),2):
        z=h@p[j]+p[j+1]
        if j==len(p)-2: return z,cache+[(h,1)]
        s=1/(1+np.exp(-z))
        cache.append((h,s*(1+z*(1-s))))
        h=z*s

def corrupt(rng,x):
    t=rng.random((len(x),1),dtype='f')
    angle=t*(np.pi/2)
    return np.cos(angle)*x+np.sin(angle)*rng.standard_normal(x.shape,dtype='f'),t

def train(root):
    rng=np.random.default_rng(18)
    X,Y=[dataset(root,s) for s in ['train','test']]
    print(len(X),len(Y))
    noisy,t=corrupt(rng,Y)
    dims=[228,256,256,256,196]
    p=[]
    for a,b in zip(dims,dims[1:]):
        p.extend([rng.standard_normal((a,b),dtype='f')*(1.4/a**.5),np.zeros(b,'f')])
    print(sum(v.size for v in p))
    ema=[v.copy() for v in p]
    m,u=[[np.zeros_like(v) for v in p] for _ in range(2)]
    for i in range(12001):
        if i%1000==0:
            print(i,np.mean((forward(ema,noisy,t)[0]-Y)**2),flush=True)
            np.savez('weights.npz',*ema)
            if i==12000: break
        clean=X[rng.integers(len(X),size=128)]
        pred,cache=forward(p,*corrupt(rng,clean))
        d=(pred-clean)/clean.size*2
        lr=.0015*(.1+.9*np.cos(i*np.pi/24000)**2)*(1-.999**(i+1))**.5/(1-.9**(i+1))
        for k in reversed(range(len(cache))):
            h,der=cache[k]
            d=d*der
            grads=h.T@d,d.sum(0)
            if k: d=d@p[2*k].T
            for j,g in enumerate(grads,2*k):
                m[j]*=.9
                m[j]+=.1*g
                u[j]*=.999
                u[j]+=.001*g*g
                p[j]-=lr*m[j]/(np.sqrt(u[j])+1e-8)
                ema[j]+=(p[j]-ema[j])*max(.005,1/(i+1))

def sample(seed=42,n=16,steps=80):
    with np.load('weights.npz') as f: p=[f[key] for key in f.files]
    rng=np.random.default_rng(seed)
    x=rng.standard_normal((n,196),dtype='f')
    history=[x]
    # Ancestral reverse diffusion with predicted clean images and posterior variance.
    for i in range(steps,0,-1):
        a,b=np.cos(np.array([i,i-1])*np.pi/(2*steps)).tolist()
        clean=forward(p,x,np.full((n,1),i/steps,'f'))[0].clip(-1,1)
        beta=1-(a/b)**2
        x=(b*beta*clean+a/b*(1-b*b)*x)/(1-a*a)
        x=x+(beta*(1-b*b)/(1-a*a))**.5*rng.standard_normal(x.shape,dtype='f')
        history.append(x)
    return np.stack(history).reshape(steps+1,n,14,14)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--train')
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    if args.train: train(args.train)
    np.save('trajectory.npy',sample(args.seed))
    from PIL import Image
    grid=np.load('trajectory.npy')[-1].reshape(4,4,14,14).transpose(0,2,1,3).reshape(56,56)
    Image.fromarray(np.uint8(127.5*(grid.clip(-1,1)+1))).resize((560,560),Image.Resampling.NEAREST).save('samples.png')
