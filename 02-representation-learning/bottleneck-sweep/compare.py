"""Render images from the saved examples, or refresh results from EMNIST."""
from autoencoder import *
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

def evaluate(folder):
    raw=images(folder,'test')
    target=labels(folder,'test')
    assert raw.shape==(116323,784)
    ids=np.array([np.flatnonzero(target==i)[0] for i in range(62)])
    x=raw[ids].astype('f')/255
    sample=dict(test_indices=ids,characters=list(NAMES),inputs=x)
    rows=[]
    for dim in DIMS:
        p=load(dim)
        z=encode(x,p)
        out=decode(z,p)
        assert z.shape==(62,dim)
        assert np.isfinite(out).all()
        sample[f'z_{dim}']=z
        sample[f'out_{dim}']=out
        err=mse(raw,p)
        rows.append((dim,sum(a.size for a in p),err,err/rows[0][2] if rows else 1.))
        print(rows[-1],flush=True)
    with (ROOT/'metrics.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['latent_dimensions','parameters','test_pixel_mse','relative_to_32'])
        writer.writerows(rows)
    np.savez_compressed(ROOT/'examples.npz',**sample)

def plot(chars, filename, title):
    with (ROOT/'metrics.csv').open() as f:
        errors=[float(row['test_pixel_mse']) for row in csv.DictReader(f)]
    sample=np.load(ROOT/'examples.npz')
    ids=[NAMES.index(c) for c in chars]
    n=len(ids)
    width=n+3.65
    height=9.15
    fig=plt.figure(figsize=(width,height),facecolor='white')
    ink,sub,teal='#122e46','#486178','#007b74'
    def text(x,y,s,size,color=ink,bold=False,align='left'):
        fig.text(x/width,1-y/height,s,ha=align,va='center',fontsize=size,
                 color=color,weight='bold' if bold else 'normal')
    def box(x,y,w,h,color):
        fig.add_artist(Rectangle((x/width,1-(y+h)/height),w/width,h/height,
                                 transform=fig.transFigure,fc=color,ec='none'))
    text(.26,.41,title,23,bold=True)
    text(.27,.91,'EMNIST ByClass    /    Same test images in every row    /    16 epochs per model',14,sub)
    text(.27,1.47,'Latent size',13,sub,True)
    text(width-.86,1.47,'Test MSE',13,sub,True,'center')
    for j,c in enumerate(chars):
        text(2.26+j,1.47,c,15,bold=True,align='center')
    for row,dim in enumerate([None,*DIMS]):
        top=1.8+row*1.01+.12*(row>0)
        text(.27,top+.46,'Original' if not dim else f'{dim}D',15 if not dim else 17,ink if not dim else teal,True)
        imgs=sample['inputs' if not dim else f'out_{dim}'][ids].reshape(-1,28,28)
        for j,im in enumerate(imgs):
            ax=fig.add_axes([(1.8+j)/width,1-(top+.92)/height,.92/width,.92/height])
            ax.imshow(im,vmin=0,vmax=1,cmap='gray',interpolation='nearest')
            ax.axis('off')
        if not dim:
            box(.27,top+1.015,width-.54,.017,'#cddce2')
        else:
            err=errors[row-1]
            text(width-.86,top+.35,f'{err:.5f}',14,ink,False,'center')
            box(width-1.42,top+.63,1.12,.075,'#e4edef')
            box(width-1.42,top+.63,1.12*err/max(errors),.075,teal)
    fig.savefig(ROOT/filename,dpi=155)
    plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path,nargs='?')
    args=parser.parse_args()
    if args.folder: evaluate(args.folder)
    plot('01258AHOXeim','emnist_latent_sweep.png','Reconstruction as the latent space shrinks')
    for i in range(0,len(NAMES),13):
        block=NAMES[i:i+13]
        plot(block,f'classes_{i//13+1}.png',f'EMNIST reconstructions  ·  {block[0]} through {block[-1]}')
