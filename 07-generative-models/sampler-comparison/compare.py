import diffusion as d
import numpy as np
N=512
with np.load('weights.npz') as f: p=[f[k] for k in f.files]
def run(method,seed=42):
    rng=np.random.default_rng(42)
    x=rng.standard_normal((N,196),dtype='f')
    if seed!=42: rng=np.random.default_rng(seed)
    states=[x]
    for i in range(80,0,-1):
        a,b=np.cos(np.array([i,i-1])*np.pi/160).tolist()
        clean=d.forward(p,x,np.full((N,1),i/80,'f'))[0].clip(-1,1)
        if method=='ddpm':
            beta=1-(a/b)**2
            x=(b*beta*clean+a/b*(1-b*b)*x)/(1-a*a)
            x=x+(beta*(1-b*b)/(1-a*a))**.5*rng.standard_normal(x.shape,dtype='f')
        elif method=='ddim':
            eps=(x-a*clean)/np.sqrt(1-a*a).item()
            x=b*clean+np.sqrt(1-b*b).item()*eps
        else: x=clean
        states.append(x)
    return np.stack(states)
if __name__=='__main__':
    paths=[run('ddpm'),run('ddpm',73),run('ddim'),run('feedback')]
    assert all(np.array_equal(z[0],paths[0][0]) for z in paths)
    assert np.array_equal(paths[0],d.sample(n=N).reshape(81,N,196))
    np.savez_compressed('results.npz',paths=np.stack([z[:,:12] for z in paths]),outputs=np.stack([z[-1] for z in paths]))
    for z in paths:
        print('rms pixel std',np.sqrt(z[-1].var(0).mean()),'unique',len(np.unique(z[-1],axis=0)))
    print('DDPM same vs shuffled RMSE',*[np.mean((paths[0][-1]-np.roll(paths[1][-1],j,0))**2)**.5 for j in [0,1]])
