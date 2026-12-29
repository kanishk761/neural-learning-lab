"""Run python compare.py references/ae.zip references/vae.zip from this folder after training."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import io,zipfile,csv,sys
import numpy as np
from scipy.stats import spearmanr
from scipy.spatial import cKDTree
from pathlib import Path
a=zipfile.ZipFile(sys.argv[1])
v=zipfile.ZipFile(sys.argv[2])
ae=np.load(io.BytesIO(a.read('test_codes.npz')))
labels=ae['class_ids']
idx=ae['test_indices']
rows=list(csv.DictReader(io.StringIO(v.read('encoder_outputs.csv').decode())))
assert np.array_equal(idx,[int(r['test_index_0_based']) for r in rows])
assert np.array_equal(labels,[int(r['label']) if r['label']!='O' else 24 for r in rows])
base=np.array([float(r['mu']) for r in rows])[:,None]
rng=np.random.default_rng(120)
i=rng.integers(0,len(labels),100000)
j=(i+rng.integers(1,len(labels),len(i)))%len(labels)
def neighbors(x):
    _,k=cKDTree(x).query(x,k=11,workers=2)
    self_mask=(k==np.arange(len(x))[:,None])
    assert (self_mask.sum(axis=1)==1).all()
    return k[~self_mask].reshape(len(x),10)
def distances(x):
    return np.linalg.norm(x[i]-x[j],axis=1)
def compare(dim,seed,y):
    x=ae[f'z_new_{dim}'].astype('d')
    xk,yk=neighbors(x),neighbors(y)
    overlap=(xk[:,:,None]==yk[:,None,:]).any(axis=2).mean()
    rho=spearmanr(distances(x),distances(y)).statistic
    class_x=(labels[xk]==labels[:,None]).mean()
    class_y=(labels[yk]==labels[:,None]).mean()
    row=[dim,seed,rho,overlap,class_x,class_y]
    if dim==1:
        row.append(spearmanr(x.ravel(),y.ravel()).statistic)
        for k in (0,1,2,8,24):
            sub=labels==k
            row.append(spearmanr(x[sub].ravel(),y[sub].ravel()).statistic)
    else:
        row.extend(['']*6)
    print(*row,flush=True)
    return row
if __name__=='__main__':
    results=[compare(1,2312,base)]
    for d,seed in [(1,606),(1,919),(2,2312),(4,2312),(8,2312),(16,2312)]:
        path=Path(f'{d}-{seed}/codes.npz')
        if not path.exists(): raise FileNotFoundError(f"Run the geometry training step for {d}D seed {seed} first.")
        c=np.load(path)
        assert np.array_equal(idx,c['test_idx']) and np.array_equal(labels,c['classes'])
        results.append(compare(d,seed,c['mean'].astype('d')))
    with open('comparison.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['dimensions','vae_seed','distance_rank_correlation','top10_overlap','same_class_AE','same_class_VAE','coordinate_rank_1d','within_0','within_1','within_2','within_8','within_O'])
        w.writerows(results)
