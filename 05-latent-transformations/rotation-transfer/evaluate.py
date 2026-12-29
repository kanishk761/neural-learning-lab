"""Evaluate on new handwriting, with separate seen-rotation and held-out groups."""
from train import SEEDS,KINDS,encode,decode,F,D,Z
import numpy as np
from scipy.ndimage import rotate
import csv, os
from pathlib import Path
GLYPHS='8AF6R2'
ANGLES=(45,90,180)
def unit(z):
    return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-8)
def classify(x,bank):
    # Predict the six-way class after undoing the REQUESTED rotation.
    a=x.reshape(-1,3,28,28)
    back=np.stack([rotate(a[:,0],-45,axes=(1,2),reshape=False,order=1,mode='grid-constant'),
                   np.rot90(a[:,1],-1,axes=(1,2)),np.rot90(a[:,2],2,axes=(1,2))],axis=1)
    scores=unit(back.reshape(-1,D))@bank.T
    # One vote per neighbour, ties broken using summed similarity.
    top=np.argpartition(scores,-5,axis=1)[:,-5:]
    weights=np.take_along_axis(scores,top,axis=1)
    votes=(np.eye(6)[top%6]*(1+weights[...,None]*.1)).sum(axis=1)
    return votes.argmax(-1).reshape(x.shape[:-1])
def measures(pred,test,bank):
    true=test[:,:,1:]
    a,b=pred>=.5,true>=.5
    iou=(a&b).sum(-1)/np.maximum(1,(a|b).sum(-1))
    mse=((pred-true)**2).mean(-1)
    near=(unit(pred)@unit(test).swapaxes(-2,-1)).argmax(-1)
    pose=near==np.arange(1,4)
    label=classify(pred,bank)
    correct=label==np.arange(6)[None,:,None]
    return dict(iou=iou,mse=mse,pose=pose,recognition=correct,both=pose&correct,guess=label)
def transform(p,kind,src,a):
    if kind in ['linear','ridge']:return src@p['M'][a]
    return src+p['offset'][a]
def predict(p,kind,test,train):
    src=encode(p,test[:,:,0].reshape(-1,D))[0]
    if kind=='ridge':
        # Least-squares maps on frozen baseline means, trained on 8, A and F only.
        u=encode(p,train[:,:12].reshape(-1,D))[0].reshape(-1,4,Z)
        x=u[:,0].astype(float)
        p['M']=np.stack([np.linalg.solve(x.T@x+np.eye(Z),x.T@u[:,a]) for a in (1,2,3)]).astype(F)
    def out(z):return decode(p,z).reshape(len(test),6,D)
    pred=np.stack([out(transform(p,kind,src,a)) for a in range(3)],axis=2)
    # The corresponding repeated moves are never included in the training loss.
    twice=out(transform(p,kind,transform(p,kind,src,1),1))
    return pred,out(src),twice
def iou(a,b):
    a,b=a>=.5,b>=.5
    return (a&b).sum(-1)/np.maximum((a|b).sum(-1),1)
def evaluate():
    train=np.load('train.npz')['images'].astype(F)/255
    test=np.load('test.npz')['images'].astype(F)/255
    bank=unit(train[:,[0,4,8,12,13,14]].reshape(-1,D))
    logs=[]
    def record(kind,seed,pred,rec,twice):
        m=measures(pred,test,bank)
        assert np.isfinite(pred).all()
        np.savez(f'pred/{kind}_{seed}.npz',pred=pred,rec=rec,twice=twice,**m)
        for group,ids in [('seen',slice(0,3)),('held',slice(3,6))]:
            r={'model':kind,'seed':seed,'split':group}
            for k,v in m.items():
                if k!='guess':r[k]=v[:,ids].mean()
            r['upright_iou']=iou(rec,test[:,:,0])[:,ids].mean()
            r['twice90_iou']=iou(twice,test[:,:,3])[:,ids].mean()
            logs.append(r)
            print(kind,seed,group,*(round(float(v),4) for v in list(r.values())[3:]),flush=True)
    src=test[:,:,0]
    record('identity',0,np.repeat(src[:,:,None],3,2),src,src)
    record('target',0,test[:,:,1:],src,test[:,:,3])
    for seed in SEEDS:
        for kind in KINDS+['ridge']:
            name='vae' if kind=='ridge' else kind
            p=dict(np.load(f'weights/{name}_{seed}.npz'))
            record(kind,seed,*predict(p,kind,test,train))
    with open('per_seed.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(logs[0]))
        w.writeheader()
        w.writerows(logs)
if __name__=='__main__':
    Path('pred').mkdir(exist_ok=True)
    evaluate()
