from train import *
import csv
from scipy.spatial import cKDTree

def score(path):
    test,y,idx=selected_images(path,'test')
    assert len(test)==27766
    choice=np.concatenate([np.flatnonzero(y==k)[:2] for k in IDS])
    T=test.astype('f')/255
    lab=np.searchsorted(IDS,y)
    targets=TARGETS[lab]
    summary=[]; byclass=[]
    samples={'test_indices':idx[choice],'original':T[choice],'labels':y[choice]}
    codes={'test_indices':idx,'labels':y}
    for seed in SEEDS:
        for method in ['seeded','control']:
            folder=ROOT/f'{method}_{seed}'
            for epoch in ([0] if method=='seeded' else [])+[1,4,16]:
                p=load(folder/('encoder.npz' if epoch==0 else f'epoch_{epoch}.npz'))
                z=encode(T,p).ravel()
                assert np.isfinite(z).all()
                key=f'{method}_{seed}_{epoch}'
                codes[key]=z
                samples['z_'+key]=z[choice]
                if epoch>0:
                    losses=[]
                    for i in range(0,len(T),512):
                        out=decode(z[i:i+512,None],p)
                        losses.extend(np.square(T[i:i+512]-out).mean(1,dtype='d'))
                    losses=np.array(losses)
                    samples[key]=decode(z[choice,None],p)
                    codes['mse_'+key]=losses
                # Exclude self for each test query.
                neighbors=cKDTree(z[:,None]).query(z[:,None],k=11)[1]
                ids=np.arange(len(y))[:,None]
                keep=(neighbors!=ids)
                keep&=np.cumsum(keep,axis=1)<=10
                nn=neighbors[keep].reshape(len(y),10)
                purity=(y[nn]==y[:,None]).mean(1)
                summary.append([seed,method,epoch,losses.mean() if epoch else '',purity.mean(),np.mean(np.square(z-targets)),np.mean(np.abs(z[:,None]-TARGETS).argmin(1)==lab)])
                for c,t,k in zip(CHARS,TARGETS,IDS):
                    m=y==k
                    byclass.append([seed,method,epoch,c,t,m.sum(),*np.percentile(z[m],[10,50,90]),z[m].mean(),losses[m].mean() if epoch else '',purity[m].mean()])
    for filename,header,rows in [('scores.csv','seed,method,reconstruction_epoch,test_pixel_mse,top10_same_class,scalar_target_mse,nearest_original_target_accuracy',summary),
                                 ('classes.csv','seed,method,reconstruction_epoch,class,initial_target,count,p10,median,p90,mean,test_pixel_mse,top10_same_class',byclass)]:
        with open(ROOT/filename,'w',newline='') as f:
            w=csv.writer(f);w.writerow(header.split(','));w.writerows(rows)
    np.savez_compressed(ROOT/'examples.npz',**samples)
    np.savez_compressed(ROOT/'test_codes.npz',**codes)
    for row in summary:
        if row[2] in [0,16]:print(row)
    for row in byclass:
        if row[0]==42 and row[2] in [0,16]:print(row[1:4],np.round(row[6:10],3))
if __name__=='__main__':
    import sys
    score(Path(sys.argv[1]))
