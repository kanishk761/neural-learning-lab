"""Run with python continuous.py in the supplied folder. Dependencies in requirements.txt.
Each trained VAE stays frozen. No test image is used for fitting or model selection.
"""
from train import SEEDS, encode, decode
import csv
import numpy as np
from scipy.ndimage import rotate
def rot(x,angle):
    a=x.reshape(-1,28,28)
    if angle%90==0:return np.rot90(a,angle//90,axes=(1,2)).reshape(-1,784)
    return rotate(a,angle,axes=(1,2),reshape=False,order=1,mode='grid-constant').reshape(-1,784)
def features(degrees):
    r=np.deg2rad(degrees)*np.arange(1,6)
    return np.r_[np.cos(r)-1,np.sin(r)]
def matrix(C,degrees):
    return np.eye(24)+np.tensordot(features(degrees),C,axes=1)
def iou(x,y):
    x,y=x>=.5,y>=.5
    return (x&y).sum(1)/np.maximum(1,(x|y).sum(1))
if __name__=='__main__':
    x=np.load('train.npz')['images'][:,[0,4,8]].reshape(-1,784).astype('f')/255
    t=np.load('test.npz')['images'][:,:,0].reshape(-1,784).astype('f')/255
    grid=np.arange(0,360,30)
    views=[rot(x,a) for a in grid]
    pinv=np.linalg.pinv(np.stack([features(a) for a in grid]))
    rows=[]
    for seed in SEEDS:
        p=dict(np.load(f'../rotation-transfer/weights/vae_{seed}.npz'))
        enc=lambda X:encode(p,X)[0].astype(float)
        u=enc(x)
        # Ridge fits of residual maps, then least-squares projection onto periodic basis.
        L=np.linalg.solve(u.T@u+np.eye(24),u.T)
        C=np.tensordot(pinv,np.stack([L@(enc(v)-u) for v in views]),axes=1)
        assert np.allclose(matrix(C,360),np.eye(24))
        np.save(f'map_{seed}.npy',C)
        z=enc(t)
        end=z@matrix(C,90)
        for a in [10,20,40,50,70,80]:
            true=rot(t,a)
            straight=z+(a/90)*(end-z)
            curved=z@matrix(C,a)
            for method,zh in [('straight',straight),('periodic',curved)]:
                vals=iou(decode(p,zh),true).reshape(-1,6)
                for i,g in enumerate('8AF6R2'):
                    rows.append((seed,a,g,method,vals[:,i].mean()))
        print(seed,flush=True)
    with open('scores.csv','w') as fp:
        w=csv.writer(fp)
        w.writerow(['seed','angle','glyph','path','ink_iou'])
        w.writerows(rows)
    for gs in ['8','6R2']:
        for m in ['straight','periodic']:
            print(gs,m,np.mean([v for s,a,g,k,v in rows if g in gs and k==m]))
