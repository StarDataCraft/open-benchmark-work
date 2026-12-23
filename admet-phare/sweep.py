import numpy as np, pandas as pd, lightgbm as lgb, warnings, time, sys
from common import *
warnings.filterwarnings('ignore')
Xtr,Xte,tr,te,raw,meta=load(); fold=folds()
cols=np.array(Xtr.columns)
desc=np.array([c.startswith('d_') or c.startswith('k_') for c in cols])
BASE=dict(objective='regression_l1',verbose=-1,n_jobs=2,random_state=0,
          subsample=0.8,subsample_freq=1,reg_lambda=1.0)
CFG={
 'A_base'      :dict(n_estimators=600,learning_rate=0.04,num_leaves=31,min_child_samples=20,colsample_bytree=0.4),
 'B_shallow'   :dict(n_estimators=800,learning_rate=0.04,num_leaves=15,min_child_samples=40,colsample_bytree=0.4),
 'C_vshallow'  :dict(n_estimators=1200,learning_rate=0.03,num_leaves=15,max_depth=5,min_child_samples=60,colsample_bytree=0.3),
 'D_lowcs'     :dict(n_estimators=900,learning_rate=0.04,num_leaves=31,min_child_samples=30,colsample_bytree=0.15),
 'E_slow'      :dict(n_estimators=1800,learning_rate=0.015,num_leaves=15,min_child_samples=40,colsample_bytree=0.3),
}
FEAT={'all':np.ones(len(cols),bool),'desc':desc}
res={}
for ep in REG:
    y_lin=tr[ep].values; m=~np.isnan(y_lin); y=to_scored(y_lin[m],ep); fi=fold[m]
    for fn,fm in FEAT.items():
        Xi=Xtr.values[np.ix_(m,fm)]
        for cn,cp in CFG.items():
            if fn=='desc' and cn not in ('A_base','C_vshallow','E_slow'): continue
            t0=time.time(); p=np.zeros(len(y))
            for f in range(5):
                v=fi==f
                p[v]=lgb.LGBMRegressor(**BASE,**cp).fit(Xi[~v],y[~v]).predict(Xi[v])
            r=rae(y,p); res[(ep,fn,cn)]=r
            print(f'{ep:20s} {fn:5s} {cn:11s} RAE={r:.4f}  ({time.time()-t0:.0f}s)',flush=True)
            np.save(f'/home/claude/phare/cache/p_{ep}_{fn}_{cn}.npy',p)
print('\n=== macro averages ===')
keys=sorted({(f,c) for (_,f,c) in res})
for f,c in keys:
    vs=[res[(ep,f,c)] for ep in REG if (ep,f,c) in res]
    if len(vs)==4: print(f'{f:5s} {c:11s} MA-RAE={np.mean(vs):.4f}')
