import numpy as np, pandas as pd, lightgbm as lgb, warnings
from sklearn.metrics import matthews_corrcoef
from common import *
warnings.filterwarnings('ignore')
Xtr,Xte,tr,te,raw,meta=load(); fold=folds()
y=tr.hERG_Tier.values; inh=tr.hERG_Inhibition.values
m=~np.isnan(y); Y=y[m].astype(int); Xi=Xtr.values[m]; fi=fold[m]; INH=inh[m]
print('class balance',np.bincount(Y),'n=',len(Y))
P=dict(objective='multiclass',num_class=3,n_estimators=900,learning_rate=0.03,num_leaves=15,
       min_child_samples=40,subsample=0.8,subsample_freq=1,colsample_bytree=0.3,
       reg_lambda=1.0,verbose=-1,n_jobs=2,random_state=0)
PR=dict(objective='regression_l1',n_estimators=1800,learning_rate=0.015,num_leaves=15,
        min_child_samples=40,subsample=0.8,subsample_freq=1,colsample_bytree=0.3,
        reg_lambda=1.0,verbose=-1,n_jobs=2,random_state=0)
P1=np.zeros((len(Y),3)); REGP=np.zeros(len(Y))
for f in range(5):
    v=fi==f; t=~v
    P1[v]=lgb.LGBMClassifier(**P).fit(Xi[t],Y[t]).predict_proba(Xi[v])
    REGP[v]=lgb.LGBMRegressor(**PR).fit(Xi[t],INH[t]).predict(Xi[v])   # predict % inhibition
print('direct multiclass   MCC=%.4f'%matthews_corrcoef(Y,P1.argmax(1)))
# route the regression prediction through the official tier thresholds (<30 ->0, 30-70 ->1, >=70 ->2)
tier=lambda p,a,b: np.where(p<a,0,np.where(p<b,1,2))
print('regress->tiers(30,70) MCC=%.4f'%matthews_corrcoef(Y,tier(REGP,30,70)))
best=(0,30,70)
for a in np.arange(10,46,1.0):
    for b in np.arange(a+5,96,1.0):
        s=matthews_corrcoef(Y,tier(REGP,a,b))
        if s>best[0]: best=(s,a,b)
print('regress->tiers tuned  MCC=%.4f (cut %.0f,%.0f)'%best)
# class-prior reweighting of multiclass probabilities
bw=(0,1.0,1.0)
for w1 in np.arange(0.6,2.61,0.1):
    for w2 in np.arange(0.6,2.61,0.1):
        s=matthews_corrcoef(Y,(P1*np.array([1,w1,w2])).argmax(1))
        if s>bw[0]: bw=(s,w1,w2)
print('multiclass reweighted MCC=%.4f (w %.1f,%.1f)'%bw)
# blend: average of class probs and tier-probability from regression
np.save('/home/claude/phare/cache/herg_proba.npy',P1); np.save('/home/claude/phare/cache/herg_reg.npy',REGP)
np.save('/home/claude/phare/cache/herg_Y.npy',Y); np.save('/home/claude/phare/cache/herg_mask.npy',m); np.save('/home/claude/phare/cache/herg_fold.npy',fi)
