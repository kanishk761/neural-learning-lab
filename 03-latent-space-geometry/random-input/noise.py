"""Use fresh, independent Gaussian decoder inputs and real EMNIST 1s as targets."""
from base import *
import csv,sys
from multiprocessing import get_context

def read_ones(folder,split):
    indices=np.flatnonzero(labels(folder,split)==1)
    return images(folder,split)[indices].astype('f')/255, indices

def mse(a,b):return float(np.square(a-b).mean(dtype='d'))
def variation(a):return float(a.var(axis=0,dtype='d').mean())
def predict(z,p):
    h=np.maximum(z@p[0]+p[1],0)
    out=1/(1+np.exp(-np.clip(h@p[2]+p[3],-80,80)))
    return h,out

def fit(seed):
    # Use only the decoder from the same initialization as in the encoder controls.
    p=init(np.random.default_rng(seed),2)[4:]
    update=optimizer(p)
    shuffle=np.random.default_rng(seed)
    init(shuffle,32) # match minibatch order with previous experiment
    noise=np.random.default_rng([seed,1])
    assess=np.random.default_rng([seed,2])
    # Hold test noise fixed across epochs so changes are due to training.
    ztest=assess.standard_normal((len(test),2),dtype=np.float32)
    history=[]
    snapshots=[]
    for epoch in range(EPOCHS+1):
        if epoch:
            lr=.002 if epoch<=10 else (.0008 if epoch<=14 else .0003)
            order=shuffle.permutation(len(train))
            for i in range(0,len(train),BATCH):
                x=train[order[i:i+BATCH]]
                z=noise.standard_normal((len(x),2),dtype=np.float32)
                h,out=predict(z,p)
                delta=(out-x)/len(x) # sigmoid plus binary cross-entropy
                dh=(delta@p[2].T)*(h>0)
                update([z.T@dh,dh.sum(0),h.T@delta,delta.sum(0)],lr)
        out=predict(ztest,p)[1]
        v=variation(out)
        history.append([seed,epoch,mse(out,test),mse(out,avg),v,v/test_variance])
        snapshots.append(out[sel])
    save('decoder_'+str(seed)+'.npz',p)
    np.savez_compressed(f'examples_{seed}.npz',ids=ids[sel],inputs=ztest[sel],targets=test[sel],outputs=np.array(snapshots),mean=avg)
    print(history[-1],flush=True)
    return history
if __name__=='__main__':
    folder=Path(sys.argv[1])
    train,_=read_ones(folder,'train')
    test,ids=read_ones(folder,'test')
    avg=train.mean(0,dtype='d').astype('f')
    test_variance=variation(test)
    sel=np.array([540,3944,5316,3665,306,777,1634,1758,5734,1346])
    print('n_train,n_test,mean_prediction_MSE,test_variance',len(train),len(test),mse(avg,test),test_variance,flush=True)
    with get_context('fork').Pool(3) as pool:runs=pool.map(fit,SEEDS)
    with open('noise_scores.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['seed','epoch','test_MSE','MSE_to_training_mean','output_pixel_variance','variance_ratio_to_test'])
        for h in runs:w.writerows(h)
    print('Final means',np.mean([run[-1][2:] for run in runs],axis=0))
