import diffusion as d
import numpy as np
import gzip,sys
from pathlib import Path
def digits(split,count):
    stem=str(Path(sys.argv[1])/('emnist-byclass-'+split))
    with gzip.open(stem+'-labels-idx1-ubyte.gz') as f:
        y=np.frombuffer(f.read(),np.uint8,offset=8)
    ids=np.concatenate([np.where(y==i)[0][:count] for i in range(10)])
    with gzip.open(stem+'-images-idx3-ubyte.gz') as f:
        x=np.frombuffer(f.read(16+784*(int(ids.max())+1)),np.uint8,offset=16).reshape(-1,28,28)[ids].transpose(0,2,1)
    return x.reshape(-1,14,2,14,2).mean((2,4),dtype='f').reshape(-1,196)/127.5-1,y[ids]
X,Y=digits('train',2000)
test,labels=digits('test',500)
def predict(x):
    out=[]
    for chunk in np.array_split(x,20):
        dist=(X**2).sum(1)-2*chunk@X.T
        nn=Y[np.argpartition(dist,4,axis=1)[:,:5]]
        out.extend(np.bincount(row).argmax() for row in nn)
    return np.array(out)
pred=predict(test)
print('accuracy, recall8',np.mean(pred==labels),np.mean(pred[labels==8]==8))
for z in [test[labels==8],*np.load('results.npz')['outputs']]:
    print('RMS spread, distinct 8-bit, predicted 8 count', np.sqrt(z.astype(float).var(0).mean()),len(np.unique(np.rint((z+1)*127.5),axis=0)),sum(predict(z)==8))
