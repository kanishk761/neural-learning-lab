"""Two synthetic demonstrations of inductive bias. Run with Python 3 and NumPy.
python learning_efficiency.py --seeds 20 --csv runs.csv
All training is full-batch Adam with analytic backpropagation. These are
independent demonstrations, not reproductions of any published benchmark.
"""
import argparse
import csv
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

def adam(params, backward, steps, lr):
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for step in range(1, steps + 1):
        grads = backward()
        for i, (p, g) in enumerate(zip(params, grads)):
            m[i] = .9*m[i] + .1*g
            v[i] = .999*v[i] + .001*g*g
            p -= lr*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-8)

def images(rng, n):
    # Each of 8 positions hosts a horizontal and a vertical bar equally often.
    # The other 7 patches are background. Every pixel has fresh Gaussian noise.
    pos = np.tile(np.repeat(np.arange(8), 2), n//16)
    sign = np.tile([-1., 1.], n//2)
    x = rng.normal(0, .12, (n, 8, 9))
    for s, indices in [(-1, [3,4,5]), (1, [1,4,7])]:
        rows = np.where(sign == s)[0][:, None]
        x[rows, pos[rows], indices] += 1.
    return x, sign, sign*np.where(pos < 4, 1., -1.)

def bar_task(seed):
    rng = np.random.default_rng(seed)
    train = images(rng, 512)
    test = images(rng, 4096)
    w0 = rng.normal(0, .02, (9, 1))
    for index, task in enumerate(('orientation', 'reverse_half'), start=1):
        for n in [16, 64, 512]:
            for model in ['shared', 'dense']:
                # A single linear 3x3 filter plus sum pooling, or eight
                # independent 3x3 filters plus sum pooling (= a dense logit).
                # Identical initial predictions, training data, loss, and optimizer.
                if model == 'shared':
                    features = lambda a: a.sum(axis=1)
                    w = w0.copy()
                else:
                    features = lambda a: a.reshape(len(a), -1)
                    w = np.tile(w0, (8, 1))
                x, y = features(train[0][:n]), train[index][:n, None]
                xt, yt = features(test[0]), test[index][:, None]
                b = np.zeros(1)
                def backward():
                    grad = -y/(1 + np.exp(y*(x@w+b)))/n
                    return [x.T@grad, grad.sum(0)]
                adam([w,b], backward, 300, .03)
                acc = lambda u,t: float(np.mean((u@w+b)*t > 0)*100)
                yield [seed, task, n, model, w.size+1, acc(x,y), acc(xt,yt), None]

def product_task(seed):
    rng = np.random.default_rng(50000+seed)
    x = rng.uniform(-1, 1, (128,2))
    test = rng.uniform(-1, 1, (4096,2))
    # Uniform test on the larger square with the entire training domain removed.
    extra = rng.uniform(-2, 2, (8192,2))
    extra = extra[np.abs(extra).max(axis=1)>1][:4096]
    target = lambda a: a[:,0:1]*a[:,1:2]
    y = target(x)
    for model in ('relu','tanh','sigmoid','product'):
        init = np.random.default_rng(70000+seed)
        mult = model == 'product'
        h = 18 if mult else 32
        k = 2*h if mult else h
        w = init.normal(0, 1/np.sqrt(2), (2,k))
        b = init.normal(0, .1, k)
        v = init.normal(0, 1/np.sqrt(h), (h,1))
        c = np.zeros(1)
        def hidden(z):
            if mult:
                return z[:,:h]*z[:,h:]
            if model == 'relu':
                return np.maximum(0,z)
            if model == 'tanh':
                return np.tanh(z)
            return 1/(1+np.exp(-z))
        def backward():
            z = x@w+b
            a = hidden(z)
            g = 2*(a@v+c-y)/len(x)
            q = g@v.T
            if mult:
                dz = np.concatenate([q*z[:,h:],q*z[:,:h]],axis=1)
            elif model == 'relu':
                dz = q*(z>0)
            elif model == 'tanh':
                dz = q*(1-a*a)
            else:
                dz = q*a*(1-a)
            return [x.T@dz, dz.sum(0), a.T@g, g.sum(0)]
        params = [w,b,v,c]
        adam(params,backward,1500,.01)
        def rmse(u):
            return float(np.sqrt(np.mean((hidden(u@w+b)@v+c-target(u))**2)))
        yield [seed,'xy',len(x),model,sum(p.size for p in params),rmse(x),rmse(test),rmse(extra)]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=20)
    parser.add_argument('--csv', help='Optional output for all runs')
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error('Please choose at least one seed')
    rows = []
    for seed in range(args.seeds):
        rows.extend(bar_task(seed))
        rows.extend(product_task(seed))
    if args.csv:
        with open(args.csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['seed','task','n','model','parameters','train','test','outside'])
            writer.writerows(rows)
    print('Bar tasks: mean accuracy (%) and standard deviation over seeds.')
    print('xy: median RMSE over seeds, then the 25th and 75th percentiles.')
    print('Task, n, model, parameters | train | test | outside (xy only)')
    for key in dict.fromkeys(tuple(r[1:5]) for r in rows):
        values = np.array([r[5:] for r in rows if tuple(r[1:5])==key],float)
        if key[0]=='xy':
            stats = ['%.5g [%.5g, %.5g]' % tuple(np.percentile(col,[50,25,75])) for col in values.T]
        else:
            stats = ['%.2f +/- %.2f' % (col.mean(),col.std()) for col in values.T[:2]]
        print(*key, '|', ' | '.join(stats))
if __name__ == '__main__':
    main()
