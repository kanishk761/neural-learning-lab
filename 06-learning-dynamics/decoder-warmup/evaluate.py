from train import *
from scipy.spatial import cKDTree
import csv
METHODS=['seeded','warm','control']

def evaluate(path):
    t,y,idx=selected_images(path,'test')
    x=t.astype('f')/255
    assert len(y)==27766
    lab=np.searchsorted(IDS,y)
    choices=np.concatenate([np.flatnonzero(y==k)[:2] for k in IDS])
    examples={'original':x[choices],'indices':idx[choices],'labels':y[choices]}
    metrics=[]
    centers=[]
    codes={'labels':y,'indices':idx,'targets':TARGETS}
    for seed in SEEDS:
        pre=load(ROOT/f'seeded_{seed}/encoder.npz')
        for method in METHODS:
            folder=ROOT/f'{method}_{seed}'
            for epoch in ([0] if method=='seeded' else [])+[1,4,16]:
                model=pre if epoch==0 else load(folder/f'epoch_{epoch}.npz')
                if method=='warm' and epoch<=4:
                    assert all(np.array_equal(a,b) for a,b in zip(pre,model[:4]))
                z=encode(x,model)
                assert z.shape==(len(x),2) and np.isfinite(z).all()
                key=f'{method}_{seed}_{epoch}'
                codes[key]=z
                err=None
                if epoch>0:
                    err=np.concatenate([np.square(decode(z[i:i+512],model)-x[i:i+512]).mean(1,dtype='d') for i in range(0,len(x),512)])
                    assert np.isfinite(err).all()
                    examples[key]=decode(z[choices],model)
                neighbors=cKDTree(z).query(z,k=11)[1]
                keep=neighbors!=np.arange(len(y))[:,None]
                nn=neighbors[keep & (np.cumsum(keep,axis=1)<=10)].reshape(len(y),10)
                purity=(lab[nn]==lab[:,None]).mean(1)
                near=np.square(z[:,None]-TARGETS[None]).sum(-1).argmin(1)
                metrics.append([method,seed,epoch,err.mean() if epoch else '',purity.mean(),np.mean(near==lab),np.mean(np.square(z-TARGETS[lab]).sum(-1))])
                if epoch==16 or epoch==0:print(metrics[-1],flush=True)
                for i,c in enumerate(CHARS):
                    mask=lab==i
                    median=np.median(z[mask],axis=0)
                    centers.append([method,seed,epoch,c,*TARGETS[i],*median,purity[mask].mean(),err[mask].mean() if epoch else ''])
    for filename,header,rows in [('scores.csv','method,seed,epoch,test_mse,neighbor_purity,nearest_target_accuracy,mean_squared_distance_to_target',metrics),('centers.csv','method,seed,epoch,class,target_x,target_y,median_x,median_y,neighbor_purity,test_mse',centers)]:
        with (ROOT/filename).open('w',newline='') as f:
            w=csv.writer(f); w.writerow(header.split(','));w.writerows(rows)
    np.savez_compressed(ROOT/'examples.npz',**examples)
    np.savez_compressed(ROOT/'test_codes.npz',**codes)

if __name__=='__main__':
    import sys
    evaluate(Path(sys.argv[1]))
