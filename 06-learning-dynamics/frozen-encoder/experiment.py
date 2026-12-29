from base import *
import csv,sys
from multiprocessing import get_context

def read_ones(folder,split):
    indices=np.flatnonzero(labels(folder,split)==1)
    return images(folder,split)[indices].astype('f')/255, indices

def mse(a,b):return float(np.square(a-b).mean(dtype='d'))
def fit(job):
    seed,mode=job
    frozen=mode=='frozen'
    p=init(np.random.default_rng(seed),2)
    original=[a.copy() for a in p[:4]]
    if frozen:
        for a in p[:4]:a.flags.writeable=False
        codes=encode(train,p)
    z0=encode(test,p)
    update=optimizer(p[4:] if frozen else p)
    rng=np.random.default_rng(seed)
    init(rng,32) # preserve previous experiment's shuffle generator state
    prefix=mode+'_'+str(seed)
    history=[]
    for epoch in range(EPOCHS+1):
        if epoch:
            lr=.002 if epoch<=10 else (.0008 if epoch<=14 else .0003)
            order=rng.permutation(len(train))
            for i in range(0,len(train),BATCH):
                j=order[i:i+BATCH]
                x=train[j]
                if frozen:
                    z=codes[j]
                    g=np.maximum(z@p[4]+p[5],0)
                    out=1/(1+np.exp(-np.clip(g@p[6]+p[7],-80,80)))
                else:
                    h,z,g,out=forward(x,p)
                delta=(out-x)/len(x)
                dg=(delta@p[6].T)*(g>0)
                grads=[z.T@dg,dg.sum(0),g.T@delta,delta.sum(0)]
                if not frozen:
                    dz=dg@p[4].T
                    dh=(dz@p[2].T)*(h>0)
                    grads=[x.T@dh,dh.sum(0),h.T@dz,dz.sum(0)]+grads
                update(grads,lr)
        zt=encode(test,p)
        pred=decode(zt,p)
        if frozen:
            assert all(a.tobytes()==b.tobytes() for a,b in zip(original,p[:4]))
            assert np.array_equal(zt,z0)
        history.append([mode,seed,epoch,mse(pred,test),float(np.max(np.abs(zt-z0)))])
        if epoch in (0,1,4,16): print(history[-1],flush=True)
    save(prefix+'.npz',p)
    np.savez_compressed(prefix+'_codes.npz',start=z0,final=zt,indices=test_ids)
    return history
if __name__=='__main__':
    folder=Path(sys.argv[1])
    train,train_ids=read_ones(folder,'train')
    test,test_ids=read_ones(folder,'test')
    avg=train.mean(0,dtype='d').astype('f')
    print('train, test, mean image test MSE',len(train),len(test),mse(avg,test),flush=True)
    np.save('mean.npy',avg)
    with get_context('fork').Pool(6) as pool:
        runs=pool.map(fit,[(s,m) for s in SEEDS for m in ['frozen','joint']])
    with open('scores.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['mode','seed','epoch','test_MSE','max_abs_coordinate_change'])
        w.writerow(['mean','all',0,mse(avg,test),''])
        for h in runs:w.writerows(h)
