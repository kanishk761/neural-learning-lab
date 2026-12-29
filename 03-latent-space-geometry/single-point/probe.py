from train import *
avg=np.load('mean.npy')
pairs=np.array([[.5,.5],[.6,.6],[1,1],[0,0],[-.5,-.5],[5,5],[-5,5],[5,-5],[-5,-5],[1.5,.5],[-.5,.5],[.5,1.5],[.5,-.5],[1.5,1.5],[-.5,1.5]],dtype='f')
with open('probes.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['seed','z1','z2','distance','MSE_to_mean','initially_inactive_now_active','MSE_to_mean_with_those_units_removed'])
    for seed in SEEDS:
        p=model(seed)
        inactive=predict(point,init(np.random.default_rng(seed),2)[4:])[0][0]==0
        print(seed,'units always off at training point',inactive.sum(), (predict(point,p)[0]==0).sum())
        ablated=[a.copy() for a in p]
        ablated[2][inactive]=0
        h,out=predict(pairs,p)
        other=predict(pairs,ablated)[1]
        for z,r,g,k in zip(pairs,out,h,other):
            row=[seed,*z,np.linalg.norm(z-point),mse(r,avg),(g[inactive]>0).sum(),mse(k,avg)]
            w.writerow(row)
            if seed==42:print(np.round(row,6))
