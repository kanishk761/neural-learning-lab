"""Small pilot on sklearn digits. Run with python rotation_audit.py.
Tested with numpy 2.3.5 and scikit-learn 1.8.0. Prints CSV on stdout.
This extends rotation_pilot.py with bounds on balanced orientation prediction.
Each held-out digit contributes both orientations. The latent-only observer
receives one sample, without the optional decoder pose input. If the source
digit index were also provided, the best accuracy for each pair would be
(1 + TV(q0,q1))/2. Pinsker bounds TV by sqrt(KL/2) in either direction
with natural logarithms. Averaging this bound over pairs therefore also
bounds accuracy without the source index. This is a finite-test-mixture
bound, with no guarantee on other data or multiple samples.
The equal-means column is a counterfactual that removes mean differences.
The actual single-sample bound uses the learned means and variances.
Scores are exploratory. All three training seeds share one data split.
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
    m0,m1=my[::2],my[1::2]
    a,b=ly[::2],ly[1::2]
    def bound(delta):
        kl01=.5*(np.expm1(a-b)-(a-b)+delta**2*np.exp(-b)).sum(1)
        kl10=.5*(np.expm1(b-a)-(b-a)+delta**2*np.exp(-a)).sum(1)
        kl = np.maximum(0., np.minimum(kl01,kl10))
        return .5+.5*np.minimum(1,np.sqrt(kl/2)).mean()
    return np.array([probe(mu,my),probe(lv,ly),probe(mu,my,True),np.mean(base),np.mean(swap)-np.mean(base),bound(0.),bound(m0-m1)])

if __name__ == "__main__":
    import csv, sys
    writer = csv.writer(sys.stdout)
    writer.writerow(["decoder_given_pose", "alignment", "seed", "rotation_acc_mu",
                     "rotation_acc_logvar", "digit_acc_mu", "pixel_BCE_sum_per_image",
                     "swap_BCE_change", "equal_means_z_upper_bound", "actual_z_upper_bound"])
    for pose in [True,False]:
        for mode in ["mean","both","none"]:
            scores = []
            for seed in (41,42,43):
                row = run(seed, mode, pose)
                assert np.isfinite(row).all() and np.all((row[-2:] >= .5) & (row[-2:] <= 1))
                scores.append(row)
                writer.writerow([int(pose), mode, seed, *row])
            writer.writerow([int(pose), mode, "avg", *np.mean(scores, axis=0)])
            sys.stdout.flush()

