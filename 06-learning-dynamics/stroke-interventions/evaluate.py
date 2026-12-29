from shape_test import *
import sys
def measure(P,inputs,classes):
    z=encode(inputs,P)
    assert np.isfinite(z).all()
    for k,ch in zip(IDS,CHARS):
        a=z[classes==k]
        x=inputs[classes==k]
        pre=a@P[4]+P[5]
        o=decode(a,P)
        # Per-pixel, per-direction RMS response to a unit change, before and after sigmoid.
        D0=np.zeros_like(a[:,0])
        D1=D0.copy()
        for j in range(2):
            logits_grad=((pre>0)*P[4][j])@P[6]
            D0+=np.mean(logits_grad**2,axis=1)/2
            D1+=np.mean((logits_grad*o*(1-o))**2,axis=1)/2
        yield [ch,len(a),float(x.mean()),float((x<.01).mean()),float(np.linalg.norm(np.std(a,axis=0))),float(np.median(np.sqrt(D0))),float(np.median(np.sqrt(D1))),float((o<.01).mean()),float(np.mean((x-o)**2))]
if __name__=='__main__':
    src=Path(sys.argv[1]);old=Path(sys.argv[2])
    test,y,idx=selected_images(src,'test')
    images={}
    out=[]
    for condition in ['control','warm','seeded','wider_1','narrower_2']:
        x=transform(test,y,condition).astype('f')/255
        for k in [1,2]:
            images[f'{condition}_{k}']=x[y==k][:5]
        for seed in SEEDS:
            root=ROOT if condition in ('wider_1','narrower_2') else old
            model=load(root/f'{condition}_{seed}'/'epoch_16.npz')
            rows=list(measure(model,x,y))
            print(condition,seed,np.round([r[4] for r in rows],3),flush=True)
            out.extend([[condition,seed]+r for r in rows])
    with open(ROOT/'metrics.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['method','seed','label','count','ink','near_zero_input','spread','sensitivity_before_sigmoid','sensitivity_after_sigmoid','near_zero_decoded','recon_mse']);w.writerows(out)
    np.savez_compressed(ROOT/'examples.npz',**images)
    for name in ['control','warm','seeded','wider_1','narrower_2']:
        print(name)
        print(np.array([np.mean([r[4:] for r in out if r[0]==name and r[2]==c],axis=0) for c in CHARS]).round(4))
