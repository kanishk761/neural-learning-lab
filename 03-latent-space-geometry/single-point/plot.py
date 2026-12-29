from train import *
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
p=model(42)
avg=np.load('mean.npy')
w,h=12.3,8.45
fig=plt.figure(figsize=(w,h),facecolor='white')
ink='#112e44';mut='#425e72';teal='#007869'
def text(x,y,t,sz=12,color=ink,b=False,align='left'):
    fig.text(x/w,1-y/h,t,fontsize=sz,ha=align,va='center',color=color,weight='bold' if b else 'normal')
def box(x,y,s,t,c):
    fig.add_artist(Rectangle((x/w,1-(y+t)/h),s/w,t/h,fc=c,ec='none',transform=fig.transFigure,zorder=-1))
def pic(x,y,s,v):
    a=fig.add_axes([(x-s/2)/w,1-(y+s/2)/h,s/w,s/h])
    a.imshow(v.reshape(28,28),vmin=0,vmax=1,cmap='gray',interpolation='nearest')
    a.set_axis_off()
def dec(x,y):
    return predict(np.array([[x,y]],dtype='f'),p)[1][0]
text(.28,.4,'One training point in a 2D latent space',23,ink,True)
text(.3,.91,'Each tile shows the decoder output at its coordinates. The green frame marks the only point used in training.',12.1,mut)
grid=np.arange(-1.5,2.51,.5)
for j,v in enumerate(grid):
    x=1.03+j*.694
    text(x,7.84,f'{v:g}',11,teal if j==4 else mut,j==4,'center')
    y=7.235-j*.694
    text(.49,y,f'{v:g}',11,teal if j==4 else mut,j==4,'right')
    for i,u in enumerate(grid):
        xc=1.03+i*.694
        if i==j==4:box(xc-.354,y-.354,.708,.708,'#02c2a4')
        pic(xc,y,.585 if i==j==4 else .646,dec(u,v))
text(3.806,8.19,'z₁',14,ink,True,'center');text(.32,1.31,'z₂',14,ink,True,'center')
box(7.25,1.33,4.74,6.30,'#f1f6f8')
text(7.53,1.74,'At the training point',15,ink,True)
for k,(label,im) in enumerate([('Training mean',avg),('Output at (0.5, 0.5)',dec(.5,.5))]):
    x=8.515+2.21*k
    pic(x,3.08,1.84,im)
    text(x,4.28,label,11,teal if k else ink,True,'center')
box(7.53,4.66,4.16,.013,'#cedbe1')
text(7.53,5.07,'Equal distance, opposite directions',12.5,ink,True)
for k,v in enumerate([0,1]):
    x=8.515+2.21*k;im=dec(v,v)
    pic(x,6.13,1.43,im)
    text(x,7.09,f'({v}, {v})',11,ink,True,'center')
    text(x,7.38,f'MSE {mse(im,avg):.5f}',10,mut,False,'center')
text(7.28,7.99,'MSE measures error against the training mean.',10.6,mut)
text(7.28,8.23,'EMNIST digit 1   /   Seed 42   /   16 epochs',10.6,mut)
fig.savefig('emnist_one_point.png',dpi=170)
