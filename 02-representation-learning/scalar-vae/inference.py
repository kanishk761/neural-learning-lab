"""Encode upright 28 x 28 EMNIST images or decode any scalar or vector of z values."""
from pathlib import Path
import numpy as np
from scipy.special import expit

with np.load(Path(__file__).with_name('vae_weights.npz')) as f:
    W1,b1,W2,b2,W3,b3,W4,b4 = [f[f'arr_{i}'] for i in range(8)]

def encode(images):
    x=np.asarray(images,dtype='f').reshape(-1,784)
    mu,logvar=np.split(np.maximum(x@W1+b1,0)@W2+b2,2,axis=1)
    return mu.ravel(),np.exp(0.5*logvar).ravel()

def decode(z):
    t=np.asarray(z,dtype='f').reshape(-1,1)
    return expit(np.maximum(t@W3+b3,0)@W4+b4).reshape(-1,28,28)

if __name__=='__main__':
    if not Path(__file__).with_name('examples.npz').exists():
        sweep = decode(np.linspace(-2, 2, 9))
        assert sweep.shape == (9, 28, 28) and np.isfinite(sweep).all()
        print('Decoded nine points. Train locally to verify the five example reconstructions.')
        raise SystemExit(0)
    with np.load(Path(__file__).with_name('examples.npz')) as data:
        m,s=encode(data['x'])
        assert np.allclose(m,data['m'].ravel(),atol=1.e-5)
        assert np.allclose(s,data['s'].ravel(),atol=1.e-5)
        assert np.allclose(decode(m).reshape(-1,784),data['r'],atol=1.e-5)
        print('Verified all five saved reconstructions.')
