"""Train each bottleneck from scratch on the same five-class images."""
from autoencoder import *
from multiprocessing import get_context
from contextlib import redirect_stdout

def fit(dim):
    with (ROOT/f'training_{dim}.log').open('w') as file, redirect_stdout(file):
        train(data,dim)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    data,y,idx=selected_images(args.folder,'train')
    print(len(data),dict(zip(CHARS,np.bincount(y)[IDS].tolist())),flush=True)
    if args.workers==1:
        for d in DIMS: fit(d)
    else:
        with get_context('fork').Pool(args.workers) as pool:
            pool.map(fit,DIMS)
