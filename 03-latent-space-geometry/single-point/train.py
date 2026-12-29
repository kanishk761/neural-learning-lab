"""Train on EMNIST ByClass 1s at a single latent input. Run from this directory."""
from base import *
import csv,sys
from multiprocessing import get_context

def read_ones(folder,split):
    indices=np.flatnonzero(labels(folder,split)==1)
    return images(folder,split)[indices].astype('f')/255

def mse(a,b):return float(np.square(a-b).mean(dtype='d'))
def predict(z,p):
    h=np.maximum(z@p[0]+p[1],0)
    out=1/(1+np.exp(-np.clip(h@p[2]+p[3],-80,80)))
    return h,out
point=np.array([[.5,.5]],dtype='f')
def model(seed):
    with np.load(f'fixed_{seed}.npz') as f:return [f[k] for k in ['W1','b1','W2','b2']]

def fit(seed):
    p=init(np.random.default_rng(seed),2)[4:]
    orig=[v.copy() for v in p]
    update=optimizer(p)
    shuffle=np.random.default_rng(seed)
    init(shuffle,32)
    history=[]
    for epoch in range(EPOCHS+1):
        if epoch:
            lr=.002 if epoch<=10 else (.0008 if epoch<=14 else .0003)
            order=shuffle.permutation(len(train))
            for i in range(0,len(train),BATCH):
                x=train[order[i:i+BATCH]]
                h,out=predict(point,p)
                # At a shared input, the average sigmoid/BCE logit gradient is
                # the common prediction minus the minibatch mean target.
                delta=out-x.mean(axis=0,keepdims=True)
                dh=(delta@p[2].T)*(h>0)
                update([point.T@dh,dh[0],h.T@delta,delta[0]],lr)
        out=predict(point,p)[1]
        history.append([seed,epoch,mse(out,test),mse(out,avg)])
    save(f'fixed_{seed}.npz',p)
    inactive=(predict(point,orig)[0][0]==0)
    assert np.array_equal(p[2][inactive],orig[2][inactive])
    print(history[-1], 'inactive hidden units',int(inactive.sum()),flush=True)
    return history
if __name__=='__main__':
    folder=Path(sys.argv[1])
    train=read_ones(folder,'train')
    test=read_ones(folder,'test')
    avg=train.mean(0,dtype='d').astype('f')
    print('n_train,n_test,mean_prediction_MSE',len(train),len(test),mse(avg,test),flush=True)
    np.save('mean.npy',avg)
    with get_context('fork').Pool(3) as pool:runs=pool.map(fit,SEEDS)
    with open('scores.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed','epoch','test_MSE','MSE_to_training_mean'])
        for h in runs:w.writerows(h)
    print('Final means',np.mean([run[-1][2:] for run in runs],axis=0))
