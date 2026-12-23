import numpy as np, pandas as pd
from scipy.cluster.hierarchy import fcluster
C='/home/claude/phare/cache'
sim=np.load(f'{C}/sim_train.npy').astype(np.float32); Z=np.load(f'{C}/Z.npy')
n=sim.shape[0]; tgt=np.load(f'{C}/test_maxtan.npy')
print('TARGET (real test->train): mean %.3f med %.3f <0.4 %.1f%%'%(tgt.mean(),np.median(tgt),100*(tgt<.4).mean()))
def assign(cl,k=5,seed=0):
    rng=np.random.default_rng(seed); ids=np.arange(1,cl.max()+1); rng.shuffle(ids)
    sizes=np.bincount(cl); load=np.zeros(k); fold=np.zeros(n,int)
    for c in sorted(ids,key=lambda c:-sizes[c]):
        f=int(np.argmin(load)); m=cl==c; fold[m]=f; load[f]+=m.sum()
    return fold
def report(fold,k=5):
    ms=np.zeros(n)
    for f in range(k):
        v=fold==f; t=~v
        ms[v]=sim[np.ix_(v,t)].max(1)
    return ms
rows=[]
for thr in (0.55,0.6,0.65,0.7,0.75,0.8,0.85):
    cl=fcluster(Z,t=thr,criterion='distance'); fold=assign(cl); ms=report(fold)
    rows.append((thr,cl.max(),ms.mean(),np.median(ms),100*(ms<.4).mean(),np.bincount(fold)))
    print('thr=%.2f clusters=%4d  val->train maxsim: mean %.3f med %.3f  <0.4 %.1f%%  folds=%s'%rows[-1])
# random KFold for contrast
rng=np.random.default_rng(0); rf=rng.integers(0,5,n); ms=report(rf)
print('RANDOM KFold          val->train maxsim: mean %.3f med %.3f  <0.4 %.1f%%'%(ms.mean(),np.median(ms),100*(ms<.4).mean()))
