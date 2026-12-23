import numpy as np, pandas as pd, lightgbm as lgb, warnings
from common import *
warnings.filterwarnings('ignore')
C='/home/claude/phare/cache'
Xraw=pd.read_parquet(f'{C}/Xraw.parquet').values
raw=pd.read_parquet(f'{C}/raw.parquet')
ti=np.load(f'{C}/raw_trainidx.npy'); fold=folds()
rng=np.random.default_rng(1)
fraw=np.where(ti>=0,fold[np.clip(ti,0,None)],rng.integers(0,5,len(ti)))
LIM={'HLM_CLint':(23.1,1108.8),'MDCK-MDR1_Papp':(9.336e-4,None),
     'PPB_fu':(1e-3,0.999),'RPTEC_Cytotoxicity':(0.0,99.0)}
P=dict(objective='regression_l1',n_estimators=600,learning_rate=0.04,num_leaves=31,
       min_child_samples=20,subsample=0.8,subsample_freq=1,colsample_bytree=0.4,
       reg_lambda=1.0,verbose=-1,n_jobs=2,random_state=0)
def shrunk(p,y):
    c=np.median(y); best=(1e9,1.0)
    for a in np.arange(0.4,1.31,0.02):
        r=rae(y,c+a*(p-c))
        if r<best[0]: best=(r,a)
    return best
out={}
for ep in REG:
    mod=raw[ep+'_modifier'].values; val=raw[ep].values
    unc=(mod=='='); lc=(mod=='<'); rc=(mod=='>'); L,U=LIM[ep]
    sc=(lambda v: np.log10(np.clip(v,1e-12,None))) if ep in LOG else (lambda v: v)
    yU_all=sc(val); Ls=float(sc(np.array([L]))[0]); Us=float(sc(np.array([U]))[0]) if U is not None else None
    base=np.full(len(raw),np.nan); emp=np.full(len(raw),np.nan)
    for f in range(5):
        v=unc&(fraw==f); t=unc&(fraw!=f)
        base[v]=lgb.LGBMRegressor(**P).fit(Xraw[t],yU_all[t]).predict(Xraw[v])
        lcf=lc&(fraw!=f); rcf=rc&(fraw!=f)
        Xa=np.vstack([Xraw[t],Xraw[lcf],Xraw[rcf]])
        yl=np.full(lcf.sum(),Ls); yr=np.full(rcf.sum(),Us if Us is not None else 0.0)
        for it in range(3):
            ya=np.concatenate([yU_all[t],yl,yr])
            mdl=lgb.LGBMRegressor(**P).fit(Xa,ya)
            if lcf.sum(): yl=np.minimum(mdl.predict(Xraw[lcf]),Ls)
            if rcf.sum(): yr=np.maximum(mdl.predict(Xraw[rcf]),Us)
        emp[v]=mdl.predict(Xraw[v])
    y=yU_all[unc]; b=base[unc]; e=emp[unc]
    rb,re_=rae(y,b),rae(y,e); sb,se=shrunk(b,y),shrunk(e,y)
    out[ep]=(rb,re_,sb[0],se[0])
    print(f'{ep:20s} n={unc.sum():5d}(+{lc.sum()+rc.sum():4d}c) L1={rb:.4f} +cens={re_:.4f} '
          f'+shr={sb[0]:.4f}(a{sb[1]:.2f}) +cens+shr={se[0]:.4f}(a{se[1]:.2f})',flush=True)
    np.save(f'{C}/oof_{ep}_base.npy',base); np.save(f'{C}/oof_{ep}_cens.npy',emp)
a=np.array(list(out.values()))
print(f'{"MACRO-AVG":20s} {"":14s} L1={a[:,0].mean():.4f} +cens={a[:,1].mean():.4f} '
      f'+shr={a[:,2].mean():.4f} +cens+shr={a[:,3].mean():.4f}')
