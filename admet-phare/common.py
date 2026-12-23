import numpy as np, pandas as pd
from scipy.cluster.hierarchy import fcluster
C='/home/claude/phare/cache'
REG=['HLM_CLint','MDCK-MDR1_Papp','PPB_fu','RPTEC_Cytotoxicity']
LOG=('HLM_CLint','MDCK-MDR1_Papp','PPB_fu')
def load():
    X=pd.read_parquet(f'{C}/X.parquet'); meta=pd.read_parquet(f'{C}/meta.parquet')
    tr=pd.read_parquet(f'{C}/train.parquet'); te=pd.read_parquet(f'{C}/test.parquet')
    raw=pd.read_parquet(f'{C}/raw.parquet')
    ntr=len(tr); Xtr=X.iloc[:ntr].reset_index(drop=True); Xte=X.iloc[ntr:].reset_index(drop=True)
    return Xtr,Xte,tr,te,raw,meta
def folds(k=5,thr=0.65,seed=0):
    Z=np.load(f'{C}/Z.npy'); cl=fcluster(Z,t=thr,criterion='distance')
    n=len(cl); rng=np.random.default_rng(seed); ids=np.arange(1,cl.max()+1); rng.shuffle(ids)
    sizes=np.bincount(cl); load=np.zeros(k); fold=np.zeros(n,int)
    for c in sorted(ids,key=lambda c:-sizes[c]):
        f=int(np.argmin(load)); m=cl==c; fold[m]=f; load[f]+=m.sum()
    return fold
def to_scored(y,ep):   # linear -> scored scale
    return np.log10(y) if ep in LOG else y
def rae(y,p):          # y,p already on scored scale
    return np.abs(y-p).sum()/np.abs(y-y.mean()).sum()
