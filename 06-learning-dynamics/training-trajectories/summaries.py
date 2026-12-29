import csv
import numpy as np

with open('movement.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['schedule','reconstruction_batch','reconstruction_epochs_completed','encoder_updates','class','n','median_distance_from_start','median_distance_from_origin','median_z1','median_z2'])
    for method in ['seeded','warm','control']:
        data=np.load(method+'.npz')
        Z=data['z']
        for step,z in zip(data['steps'],Z):
            dist=np.linalg.norm(z-Z[0],axis=1)
            for i,name in enumerate(['0','1','2','8','O','all']):
                part=slice(400*i,400*(i+1)) if i<5 else slice(None)
                writer.writerow([method,step,round(step/245,7),max(0,step-(980 if method=='warm' else 0)),name,len(z[part]),
                                 np.median(dist[part]),np.median(np.linalg.norm(z[part],axis=1)),*np.median(z[part],axis=0)])
