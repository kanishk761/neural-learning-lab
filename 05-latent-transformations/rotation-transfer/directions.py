"""How well do individual displacements align with a mean offset learned on 8/A/F?"""
from evaluate import *
train=np.load('train.npz')['images'].astype(F)/255
test=np.load('test.npz')['images'].astype(F)/255
with open('alignment.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['model','seed','split','angle','mean_cosine','relative_mean_magnitude'])
    for k in KINDS:
        held=[]
        for seed in SEEDS:
            p=dict(np.load(f'weights/{k}_{seed}.npz'))
            u=encode(p,train[:,:12].reshape(-1,D))[0].reshape(-1,4,Z)
            offset=(u[:,1:]-u[:,:1]).mean(0)
            v=encode(p,test.reshape(-1,D))[0].reshape(len(test),6,4,Z)
            for name,sl in [('seen',slice(0,3)),('held',slice(3,6))]:
                dif=(v[:,sl,1:]-v[:,sl,:1]).reshape(-1,3,Z)
                cos=(unit(dif)*unit(offset)).sum(-1).mean(0)
                ratio=np.linalg.norm(offset,axis=-1)/np.linalg.norm(dif,axis=-1).mean(0)
                for i,a in enumerate(ANGLES):
                    w.writerow([k,seed,name,a,cos[i],ratio[i]])
                if name=='held':held.append([cos,ratio])
        print(k,np.mean(held,axis=0).round(3))
