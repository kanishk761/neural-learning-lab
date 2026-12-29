"""Run python train.py /path/to/EMNIST-gzip-files. Requires numpy and scipy."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys, gzip, csv, struct, time
from pathlib import Path
import numpy as np
from scipy.special import expit
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../../datasets/emnist')
rng=np.random.default_rng(2312)
classes=[0,1,2,8,24]
names=['0','1','2','8','O']
def data(part):
    with gzip.open(root/f'emnist-byclass-{part}-labels-idx1-ubyte.gz','rb') as f:
        magic,n=struct.unpack('>II',f.read(8))
        labels=np.frombuffer(f.read(),dtype=np.uint8)
        assert magic==2049 and n==len(labels)
    ids=[np.flatnonzero(labels==k) for k in classes]
    if part=='train':
        ids=[rng.choice(i,2000,replace=False) for i in ids]
    ids=np.concatenate(ids)
    with gzip.open(root/f'emnist-byclass-{part}-images-idx3-ubyte.gz','rb') as f:
        assert struct.unpack('>IIII',f.read(16))==(2051,n,28,28)
        images=np.frombuffer(f.read(),dtype=np.uint8).reshape(n,28,28)[ids]
    x=images.transpose(0,2,1).reshape(len(ids),784).astype('f')/255
    return x,labels[ids],ids
X,_,trid=data('train')
T,Y,idx=data('test')
print('Train and test',X.shape,T.shape,flush=True)
def layer(i,j,s):
    return [rng.standard_normal((i,j),dtype='f')*np.float32(s),np.zeros(j,dtype='f')]
P=layer(784,128,(2/784)**.5)+layer(128,4,.03)+layer(2,128,.24)+layer(128,784,.08)
P[-1].fill(-1.5)
M=[np.zeros_like(v) for v in P]
V=[np.zeros_like(v) for v in P]
def enc(x):
    h=np.maximum(0,x@P[0]+P[1])
    m,l=np.split(h@P[2]+P[3],2,axis=1)
    return h,m,l,np.exp(l*.5)
def dec(z):
    g=np.maximum(0,z@P[4]+P[5])
    return g,g@P[6]+P[7]
def train(x,t,lr):
    h,m,l,s=enc(x)
    noise=s*rng.standard_normal(m.shape,dtype='f')
    z=m+noise
    g,f=dec(z)
    df=(expit(f)-x)/len(x)
    dg=(df@P[6].T)*(g>0)
    dz=dg@P[4].T
    # Reparameterized BCE plus analytic KL to N(0,I). Log variances are l.
    dm=dz+m/len(x)
    dl=.5*(dz*noise+(s*s-1)/len(x))
    dq=np.hstack((dm,dl))
    dh=(dq@P[2].T)*(h>0)
    grads=[x.T@dh,dh.sum(0),h.T@dq,dq.sum(0),z.T@dg,dg.sum(0),g.T@df,df.sum(0)]
    for p,u,v,d in zip(P,M,V,grads):
        u*=.9
        u+=.1*d
        v*=.999
        v+=.001*d*d
        p-=lr/(1-.9**t)*u/(np.sqrt(v/(1-.999**t))+1e-8)
def metrics():
    _,m,l,s=enc(T)
    kl=.5*(m*m+s*s-l-1).sum(1)
    err=0.
    for j in range(0,len(T),512):
        r=expit(dec(m[j:j+512])[1])
        err+=np.sum((r-T[j:j+512])**2,dtype='d')
    print('Test MSE at mean, mean KL, mean sigma',err/T.size,kl.mean(),s.mean(0),flush=True)
    return m,s,kl
if __name__=='__main__':
    start=time.time()
    t=0
    for epoch in range(1,31):
        perm=rng.permutation(len(X))
        for j in range(0,len(X),128):
            t+=1
            train(X[perm[j:j+128]],t,.002 if epoch<=22 else .00065)
        if epoch in (1,5,10,20,30):
            print(epoch,'seconds',round(time.time()-start,1),flush=True)
            m,s,kl=metrics()
    assert np.isfinite(kl).all() and s.min()>0
    print('sigma quantiles',np.quantile(s,[.05,.5,.95],axis=0))
    print('aggregate mean and std',m.mean(0),np.sqrt((s**2).mean(0)+m.var(0)))
    chosen=np.array([np.flatnonzero(Y==k)[0] for k in classes])
    for i in chosen:print(idx[i],Y[i],m[i],s[i],kl[i])
    np.savez_compressed('vae_weights.npz',*P)
    np.savez('examples.npz',x=T[chosen],r=expit(dec(m[chosen])[1]),m=m[chosen],s=s[chosen],idx=idx[chosen])
    with open('encoder_outputs.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['test_index_0_based','label','mu_1','mu_2','sigma_1','sigma_2','kl_nats'])
        for i in range(len(Y)):
            w.writerow([idx[i],names[classes.index(Y[i])],*m[i],*s[i],kl[i]])
