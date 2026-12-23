import numpy as np, pandas as pd, lightgbm as lgb, warnings
from common import *
warnings.filterwarnings('ignore')
Xtr,Xte,tr,te,raw,meta=load(); fold=folds()
print(f'{"endpoint":20s} {"n":>5s} {"median":>7s} {"L2":>7s} {"L1":>7s}')
res={}
for ep in REG:
    y_lin=tr[ep].values; m=~np.isnan(y_lin)
    y=to_scored(y_lin[m],ep); Xi=Xtr[m].values; fi=fold[m]
    pm=np.zeros(len(y)); p2=np.zeros(len(y)); p1=np.zeros(len(y))
    for f in range(5):
        v=fi==f; t=~v
        pm[v]=np.median(y[t])
        for name,obj,arr in (('l2','regression',p2),('l1','regression_l1',p1)):
            mdl=lgb.LGBMRegressor(objective=obj,n_estimators=600,learning_rate=0.04,num_leaves=31,
                min_child_samples=20,subsample=0.8,subsample_freq=1,colsample_bytree=0.4,
                reg_lambda=1.0,verbose=-1,n_jobs=2,random_state=0)
            mdl.fit(Xi[t],y[t]); arr[v]=mdl.predict(Xi[v])
    res[ep]=(rae(y,pm),rae(y,p2),rae(y,p1))
    print(f'{ep:20s} {len(y):5d} {res[ep][0]:7.4f} {res[ep][1]:7.4f} {res[ep][2]:7.4f}')
a=np.array(list(res.values()))
print(f'{"MACRO-AVG (MA-RAE)":20s} {"":5s} {a[:,0].mean():7.4f} {a[:,1].mean():7.4f} {a[:,2].mean():7.4f}')
