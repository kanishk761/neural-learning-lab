"""Plot model predictions for the second test 8. Each frame is a fresh latent decode."""
from continuous import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

p=dict(np.load('../rotation-transfer/weights/vae_11.npz'))
C=np.load('map_11.npy')
t=np.load('test.npz')['images'][1,0,0].reshape(1,-1).astype('f')/255
z=encode(p,t)[0].astype(float)
end=z@matrix(C,90)
fig=plt.figure(figsize=(8,3.7),facecolor='#f6f8fb')
def label(x,y,s,sz,col='#182c46',weight='normal',ha='center'):
    return fig.text(x,y,s,ha=ha,va='center',fontsize=sz,color=col,weight=weight)
label(.05,.90,'Rotating a handwritten 8',19,weight='bold',ha='left')
label(.05,.81,'EMNIST    /    Second test sample    /    Frozen VAE    /    Seed 11',10,'#536379',ha='left')
angle=label(.875,.875,'',22,'#00786d','bold')
dots=[]
for i,(x,title) in enumerate(zip([.18,.5,.82],['True rotation','Straight path','Periodic path'])):
    ax=fig.add_axes([x-.133,.202,.266,.54])
    color='#00786d' if i==2 else '#182c46'
    cm=LinearSegmentedColormap.from_list('ink',['#f6f8fb',color])
    dots.append(ax.imshow(np.zeros((28,28)),vmin=0,vmax=1,cmap=cm,interpolation='nearest'))
    ax.set_axis_off()
    label(x,.151,title,13,color,'bold')
line=fig.add_axes([.055,.05,.89,.036])
line.set_xlim(0,90)
line.set_ylim(-1,1)
line.axis('off')
line.plot([0,90],[0,0],lw=3,color='#d4dce6')
cursor,=line.plot([],[],lw=3,color='#00786d',marker='o',markevery=[1])
def draw(a):
    angle.set_text(f'{a}°')
    cursor.set_data([0,a],[0,0])
    for img,ar in zip(dots,[rot(t,a),decode(p,z+(a/90)*(end-z)),decode(p,z@matrix(C,a))]):
        img.set_data(ar.reshape(28,28))
for a in (0,45,90):
    draw(a)
    fig.savefig(f'check-{a}.png',dpi=90)
