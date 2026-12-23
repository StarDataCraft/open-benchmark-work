import numpy as np, pandas as pd, lightgbm as lgb, warnings, time
from common import *
warnings.filterwarnings('ignore')
Xtr,Xte,tr,te,raw,meta=load(); fold=folds()
E=dict(objective='regression_l1',n_estimators=1800,learning_rate=0.015,num_leaves=15,
       min_child_samples=40,subsample=0.8,subsample_freq=1,colsample_bytree=0.3,
       reg_lambda=1.0,verbose=-1,n_jobs=2)
def run(ep,fwd,inv,seeds=(0,)):
    y_lin=tr[ep].values; m=~np.isnan(y_lin); yl=y_lin[m]; fi=fold[m]; Xi=Xtr.values[m]
    ys=to_scored(yl,ep)                       # scoring scale
    yt=fwd(yl)                                # training scale
    p=np.zeros(len(yl))
    for f in range(5):
        v=fi==f; t=~v
        acc=np.zeros(v.sum())
        for s in seeds:
            acc+=lgb.LGBMRegressor(**E,random_state=s).fit(Xi[t],yt[t]).predict(Xi[v])
        p[v]=acc/len(seeds)
    plin=inv(p)
    return rae(ys,to_scored(np.clip(plin,1e-9,None),ep))
print('RPTEC_Cytotoxicity (scored linear):')
print('  train linear       RAE=%.4f'%run('RPTEC_Cytotoxicity',lambda y:y,lambda p:p))
print('  train log10(y+1)   RAE=%.4f'%run('RPTEC_Cytotoxicity',lambda y:np.log10(y+1),lambda p:10**p-1))
print('  train sqrt         RAE=%.4f'%run('RPTEC_Cytotoxicity',lambda y:np.sqrt(y),lambda p:np.clip(p,0,None)**2))
lg=lambda y:np.log(np.clip(y,1e-6,99.5)/(100-np.clip(y,1e-6,99.5)))
print('  train logit/100    RAE=%.4f'%run('RPTEC_Cytotoxicity',lg,lambda p:100/(1+np.exp(-p))))
print('PPB_fu (scored log10):')
print('  train log10        RAE=%.4f'%run('PPB_fu',lambda y:np.log10(y),lambda p:10**p))
lgf=lambda y:np.log(np.clip(y,1e-6,0.999)/(1-np.clip(y,1e-6,0.999)))
print('  train logit        RAE=%.4f'%run('PPB_fu',lgf,lambda p:1/(1+np.exp(-p))))
print('seed-averaging (3 seeds, best transform):')
print('  HLM   log10 x3     RAE=%.4f'%run('HLM_CLint',lambda y:np.log10(y),lambda p:10**p,seeds=(0,1,2)))
print('  MDCK  log10 x3     RAE=%.4f'%run('MDCK-MDR1_Papp',lambda y:np.log10(y),lambda p:10**p,seeds=(0,1,2)))
print('  PPB   log10 x3     RAE=%.4f'%run('PPB_fu',lambda y:np.log10(y),lambda p:10**p,seeds=(0,1,2)))
print('  RPTEC linear x3    RAE=%.4f'%run('RPTEC_Cytotoxicity',lambda y:y,lambda p:p,seeds=(0,1,2)))
