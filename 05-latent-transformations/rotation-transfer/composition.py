"""Test how well latent moves compose, without encoding between steps."""
from evaluate import *
test=np.load('test.npz')['images'].astype(F)/255
train=np.load('train.npz')['images'].astype(F)/255
def apply(z,p,k,a,n):
    for _ in range(n):
        z=transform(p,k,z,a)
    return decode(p,z).reshape(len(test),3,D)
with open('composition.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['model','seed','step_degrees','repeats','target_degrees','iou'])
    for k in KINDS+['ridge']:
        run=[]
        for s in SEEDS:
            name='vae' if k=='ridge' else k
            p=dict(np.load(f'weights/{name}_{s}.npz'))
            if k=='ridge':predict(p,k,test,train)
            src=encode(p,test[:,3:,0].reshape(-1,D))[0]
            vals=[]
            for a,n,t in [(0,1,1),(0,2,2),(0,4,3),(0,8,0),(1,1,2),(1,2,3),(1,4,0),(2,1,3),(2,2,0)]:
                v=iou(apply(src,p,k,a,n),test[:,3:,t]).mean()
                w.writerow([k,s,ANGLES[a],n,(0,45,90,180)[t],v])
                vals.append(v)
            run.append(vals)
        print(k,np.mean(run,axis=0).round(4))
