"""Small pilot on sklearn digits. Run with python rotation_pilot.py.
Requires numpy and scikit-learn. Results are exploratory, not a benchmark.
"""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def pairs(images):
    return np.stack((images,np.rot90(images, axes=(1,2))),axis=1).reshape(-1,64)
images, labels = load_digits(return_X_y=True)
images=images.reshape(-1,8,8)/16.
train,test=train_test_split(np.arange(len(images)),test_size=.25,random_state=17,stratify=labels)
X,Y=pairs(images[train]),pairs(images[test])
def run(seed,mode,pose=False,epochs=60):
    rng=np.random.default_rng(seed)
    def weights(n,m):
        return [rng.normal(size=(n,m))*np.sqrt(2/(n+m)),np.zeros(m)]
    params=weights(64,64)+weights(64,16)+weights(8+int(pose),64)+weights(64,64)
    w,b,v,c,u,d,t,f=params
    mom=[np.zeros_like(a) for a in params]
    sq=[np.zeros_like(a) for a in params]
    def encode(x):
        h=np.tanh(x@w+b)
        return h,*np.split(h@v+c,2,axis=1)
    def decode(z):
        if pose:
            z=np.column_stack((z,np.tile([-1.,1.],len(z)//2)))
        g=np.tanh(z@u+d)
        return z,g,g@t+f
    step=0
    for epoch in range(epochs):
        for ids in np.array_split(rng.permutation(len(train)),22):
            x=X.reshape(-1,2,64)[ids].reshape(-1,64)
            h,m,l=encode(x)
            noise=rng.normal(size=m.shape)*np.exp(l/2)
            z,g,a=decode(m+noise)
            # Per image: sum pixel BCE + KL to unit normal + pair penalty
            da=(1/(1+np.exp(-a))-x)/len(x)
            dg=(da@t.T)*(1-g*g)
            dz=(dg@u.T)[:,:8]
            dm=dz+m/len(x)
            dl=.5*(dz*noise+(np.exp(l)-1)/len(x))
            # Mean over pairs of 10 * squared Euclidean distance per aligned vector
            def align(p):
                diff=p[::2]-p[1::2]
                return (40/len(x))*np.stack([diff,-diff],axis=1).reshape(p.shape)
            if mode!='none': dm+=align(m)
            if mode=='both': dl+=align(l)
            dc=np.column_stack((dm,dl))
            dh=(dc@v.T)*(1-h*h)
            grads=[x.T@dh,dh.sum(0),h.T@dc,dc.sum(0),z.T@dg,dg.sum(0),g.T@da,da.sum(0)]
            step+=1
            for p,grad,avg,ss in zip(params,grads,mom,sq):
                avg[:]=.9*avg+.1*grad
                ss[:]=.999*ss+.001*grad**2
                p-=.003*(avg/(1-.9**step))/(np.sqrt(ss/(1-.999**step))+1e-8)
    _,mu,lv=encode(X)
    _,my,ly=encode(Y)
    def probe(a,b,digit=False):
        tr,te=[np.repeat(labels[i],2) if digit else np.tile([0,1],len(i)) for i in (train,test)]
        return make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)).fit(a,tr).score(b,te)
    base,swap=[],[]
    for _ in range(32):
        eps=rng.normal(size=my.shape)
        for dest,ll in [(base,ly),(swap,ly[np.arange(len(ly))^1])]:
            out=decode(my+np.exp(ll/2)*eps)[2]
            dest.append(np.mean(np.sum(np.logaddexp(0,out)-Y*out,axis=1)))
    return np.array([probe(mu,my),probe(lv,ly),probe(mu,my,True),np.mean(base),np.mean(swap)-np.mean(base)])
if __name__=='__main__':
    print('pose given, alignment, mean orientation acc, log variance orientation acc, digit acc from mean, pixel BCE sum, swap BCE increase')
    for pose in (False,True):
        for mode in ['none','mean','both']:
            scores=np.array([run(seed,mode,pose) for seed in (41,42,43)])
            print(pose,mode,scores.round(4),'avg',scores.mean(0).round(4),flush=True)
