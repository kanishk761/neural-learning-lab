"""Measure all twelve autoencoders on exactly the same five-class test subset."""
from autoencoder import *
import csv

def evaluate(folder):
    raw,y,ids=selected_images(folder,'test')
    train_ids,train_y=selected_indices(folder,'train')
    assert set(np.unique(y))==set(IDS)==set(np.unique(train_y))
    display=np.concatenate([np.flatnonzero(y==i)[:2] for i in IDS])
    sample=dict(test_indices=ids[display],inputs=raw[display].astype('f')/255,
                characters=[NAMES[k] for k in y[display]])
    with (ROOT/'counts.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['class','train_5','test'])
        for c,k in zip(CHARS,IDS):
            w.writerow([c,np.sum(train_y==k),np.sum(y==k)])
    codes={'test_indices':ids,'class_ids':y}
    rows=[]
    for d in DIMS:
        results=[]
        for baseline in (True,False):
            p=load(d,baseline)
            key=('old_' if baseline else 'new_')+str(d)
            assert p[2].shape==(128,d) and p[4].shape==(d,128)
            losses=[]
            values=[]
            for i in range(0,len(y),BATCH):
                x=raw[i:i+BATCH].astype('f')/255
                z=encode(x,p)
                out=decode(z,p)
                losses.append(np.square(x-out).mean(1,dtype='float64'))
                values.append(z)
            losses=np.concatenate(losses)
            codes['z_'+key]=np.concatenate(values)
            codes['mse_'+key]=losses
            sample['z_'+key]=codes['z_'+key][display]
            sample['out_'+key]=decode(sample['z_'+key],p)
            assert np.allclose(losses[display],np.square(sample['inputs']-sample['out_'+key]).mean(1),atol=1e-6)
            assert np.isfinite(losses).all()
            results.append(losses)
        for c in ['all',*CHARS]:
            mask=(y==NAMES.index(c)) if c!='all' else np.ones(len(y),bool)
            old,new=[v[mask].mean() for v in results]
            rows.append([d,c,mask.sum(),old,new,100*(1-new/old)])
            if c=='all' or d==1: print(*rows[-1],flush=True)
    with (ROOT/'metrics.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['dimensions','class','count','mse_trained_62','mse_trained_5','mse_reduction_percent'])
        w.writerows(rows)
    np.savez_compressed(ROOT/'examples.npz',**sample)
    np.savez_compressed(ROOT/'test_codes.npz',**codes)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    evaluate(parser.parse_args().folder)
