"""Paired, aligned inference for new runs. Not a reconstruction of old p-values."""
import numpy as np

def differences(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim!=1 or a.shape!=b.shape or not len(a):raise ValueError('Paired nonempty vectors required')
    if not (np.isfinite(a).all() and np.isfinite(b).all()):raise ValueError('Explicit common finite query set required')
    return a-b

def randomization(a,b,n=10000,seed=42):
    d=differences(a,b);obs=float(d.mean());rng=np.random.default_rng(seed);extreme=0
    if n<1:raise ValueError('n must be positive')
    for start in range(0,n,512):
        signs=rng.choice([-1.,1.],size=(min(512,n-start),len(d)))
        extreme+=int(np.sum(np.abs((signs*d).mean(axis=1))>=abs(obs)))
    return obs,(extreme+1)/(n+1),extreme

def bootstrap(a,b,n=10000,seed=42):
    d=differences(a,b);rng=np.random.default_rng(seed);means=[]
    if n<1:raise ValueError('n must be positive')
    for start in range(0,n,512):
        ix=rng.integers(0,len(d),size=(min(512,n-start),len(d)))
        means.extend(d[ix].mean(axis=1))
    return tuple(float(x) for x in np.percentile(means,[2.5,97.5]))

def holm(ps):
    if not all(np.isfinite(p) and 0<=p<=1 for p in ps):raise ValueError('Invalid p-value')
    order=sorted(range(len(ps)),key=lambda i:ps[i]);out=[0.]*len(ps);previous=0.
    for rank,i in enumerate(order):
        previous=max(previous,min(1.,(len(ps)-rank)*ps[i]));out[i]=previous
    return out
