"""Render static snapshots from saved decoder, training and sampling states."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
P = {k: ROOT/v for k,v in json.loads((ROOT/'shared/paths.json').read_text()).items()}
INK, SUB, TEAL = '#132e44', '#465d70', '#007b70'

def sheet(title, subtitle, height):
    fig = plt.figure(figsize=(11, height), facecolor='#f6f9fb')
    fig.text(.045, 1-.48/height, title, weight='bold', color=INK, fontsize=17)
    fig.text(.045, 1-.81/height, subtitle, color=SUB, fontsize=11)
    return fig

def save(fig, path):
    fig.savefig(path, dpi=145)
    plt.close(fig)

def training():
    names = ['seeded','warm','control']
    tracks = {}
    for name in names:
        with np.load(P['motion']/(name+'.npz')) as data:
            steps, z = data['steps'], data['z']
            tracks[name] = z[[list(steps).index(i) for i in (0,0 if name == "warm" else 3,3920)]]
    colors = ['#086bb2','#c15612','#008260','#7953bd','#c4336a']
    for j,(step,label) in enumerate([(0,'start'),(3,'early'),(3920,'final')]):
        fig = sheet(f'Where do the class clusters move?    /    Batch {step:,}',
                    'Same 2,000 held-out images in each panel. The warm-up keeps the encoder fixed through batch 980.', 5.25)
        for i,(name,caption) in enumerate(zip(names,['Seeded · joint training','Seeded · warm-up','Random start'])):
            ax = fig.add_axes([.05+.326*i,.15,.266,.56])
            points = tracks[name][j]
            for c,group in enumerate(np.split(points,5)):
                ax.scatter(*group.T,s=5,color=colors[c],alpha=.44, edgecolors='none')
            ax.set(xlim=(-8,8),ylim=(-8,8),aspect='equal',xticks=[-8,-4,0,4,8],yticks=[-8,-4,0,4,8])
            ax.tick_params(length=0,pad=5,labelsize=9,colors=SUB)
            ax.set_axisbelow(True)
            ax.grid(color='#e0e7ed')
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(caption,color=INK,weight='bold',pad=10,fontsize=12)
            outside = (abs(points)>8).any(axis=1).sum()
            ax.set_xlabel(f'{outside} outside view',fontsize=9,color=SUB)
        for i,g in enumerate('0128O'):
            fig.text(.36+i*.065,.026,'●  '+g,fontsize=11,weight='bold',color=colors[i])
        save(fig, P['motion']/(label+'.png'))

def denoise():
    with np.load(P['sampling']/'results.npz') as data:
        samples = data['paths'][:,80,:8].reshape(4,8,14,14)
    fig = sheet('Same initial noise, four sampling paths',
                'Step 80 of 80. Each column follows one draw. The two DDPM runs use different reverse noise.',5.6)
    for i,name in enumerate(['DDPM A','DDPM B','DDIM','Direct feedback']):
        fig.text(.045,.682-.188*i,name,fontsize=11,color=TEAL if i==3 else INK,weight='bold')
        for j in range(8):
            ax = fig.add_axes([.19+.098*j,.605-.188*i,.09,.175])
            ax.imshow(samples[i,j],vmin=-1,vmax=1,cmap='gray',interpolation='nearest')
            ax.axis('off')
    save(fig,P['sampling']/'step-80.png')

def decode():
    for d,k in enumerate(['one','two'],1):
        w = np.load(P[k]/'vae_weights.npz')
        z = np.zeros((9,d),dtype='f')
        z[:,0] = np.linspace(-2,2,9)
        a,b,c,e = [w['arr_'+str(i)] for i in range(4,8)]
        images = expit(np.maximum(z@a+b,0)@c+e).reshape(9,28,28)
        fig = sheet(f'{d}D VAE    /    Moving along the first coordinate',
                    'EMNIST   ·   Pixel means from the trained decoder.'+(' The second coordinate stays at zero.' if d==2 else ''),2.65)
        for j,img in enumerate(images):
            ax = fig.add_axes([.045+.102*j,.225,.091,.38])
            ax.imshow(img,vmin=0,vmax=1,cmap='gray',interpolation='nearest')
            ax.axis('off')
            ax.set_title(f'{z[j,0]:g}',y=-.39,color=INK,fontsize=11)
        save(fig,P[k]/'decoded.png')

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('view', choices=['training','denoise','decode'])
    args = parser.parse_args()
    globals()[args.view]()
