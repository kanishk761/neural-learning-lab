from train import *
from scipy.ndimage import maximum_filter
from multiprocessing import get_context
from contextlib import redirect_stdout
import csv
def transform(data,y,condition):
    changed=data.copy()
    if condition=='wider_1':
        mask=y==1
        a=data[mask].reshape(-1,28,28)
        changed[mask]=maximum_filter(a,size=(1,3,3),mode='constant',cval=0).reshape(-1,784)
    if condition=='narrower_2':
        mask=y==2
        a=data[mask].reshape(-1,28,28)
        new=np.zeros_like(a)
        new[:,:,7:21]=np.rint((a[:,:,::2].astype('f')+a[:,:,1::2])*.5).astype('u1')
        changed[mask]=new.reshape(-1,784)
    return changed
def go(job):
    condition,seed=job
    folder=ROOT/f'{condition}_{seed}'
    folder.mkdir(exist_ok=True)
    with open(folder/'log','w') as f,redirect_stdout(f):
        reconstruct(transform(data,labels_train,condition),init(np.random.default_rng(seed),2),seed,folder,False)
    print(job,'done',flush=True)
if __name__=='__main__':
    import sys
    source=Path(sys.argv[1])
    data,labels_train,_=selected_images(source,'train')
    with get_context('fork').Pool(6) as pool:pool.map(go,[(c,s) for c in ('wider_1','narrower_2') for s in SEEDS])
