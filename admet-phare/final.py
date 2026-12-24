import numpy as np, pandas as pd, lightgbm as lgb, warnings, time, json
from sklearn.metrics import matthews_corrcoef
from common import *
warnings.filterwarnings('ignore')
C='/home/claude/phare/cache'; O='/home/claude/phare/out'
import os; os.makedirs(O,exist_ok=True)
Xtr,Xte,tr,te,raw,meta=load(); fold=folds()
XTR=Xtr.values; XTE=Xte.values
E=dict(objective='regression_l1',n_estimators=1800,learning_rate=0.015,num_leaves=15,
       min_child_samples=40,subsample=0.8,subsample_freq=1,colsample_bytree=0.3,reg_lambda=1.0,verbose=-1,n_jobs=2)
A=dict(objective='regression_l1',n_estimators=600,learning_rate=0.04,num_leaves=31,
       min_child_samples=20,subsample=0.8,subsample_freq=1,colsample_bytree=0.4,reg_lambda=1.0,verbose=-1,n_jobs=2)
logit=lambda y,hi: np.log(np.clip(y,1e-6,hi)/(hi*1.0001-np.clip(y,1e-6,hi)))
ilogit=lambda p,hi: hi*1.0001/(1+np.exp(-p))
TF={'HLM_CLint':(lambda y:np.log10(y), lambda p:10**p),
    'MDCK-MDR1_Papp':(lambda y:np.log10(y), lambda p:10**p),
    'PPB_fu':(lambda y:logit(y,1.0), lambda p:np.clip(ilogit(p,1.0),1e-6,0.9999)),
    'RPTEC_Cytotoxicity':(lambda y:logit(y,100.0), lambda p:np.clip(ilogit(p,100.0),1e-6,99.99))}
MODELS=[(E,0),(E,1),(A,0)]
# An L1-trained ensemble predicts the conditional median and, on a logit target, comes out
# compressed toward the centre: stretching it back about the training median is worth 1.4%
# on PPB_fu. The coefficient is stable across folds (1.125-1.175) and the gain survives
# nested selection -- s chosen on four folds, scored on the fifth: 0.5752 -> 0.5673.
# The same test says no for the other three endpoints, so they are left alone.
EXPAND={'PPB_fu':1.15}
def predict_set(Xa,ya,Xb):
    acc=np.zeros(len(Xb))
    for prm,s in MODELS: acc+=lgb.LGBMRegressor(**prm,random_state=s).fit(Xa,ya).predict(Xb)
    return acc/len(MODELS)
report={}; preds={}
for ep in REG:
    f_,i_=TF[ep]; y_lin=tr[ep].values; m=~np.isnan(y_lin)
    yl=y_lin[m]; yt=f_(yl); ys=to_scored(yl,ep); fi=fold[m]; Xi=XTR[m]
    t0=time.time(); p=np.zeros(len(yl))
    for f in range(5):
        v=fi==f; p[v]=predict_set(Xi[~v],yt[~v],Xi[v])
    sx=EXPAND.get(ep,1.0); ctr=np.median(yt)
    if sx!=1.0: p=ctr+sx*(p-ctr)
    plin=i_(p); r=rae(ys,to_scored(np.clip(plin,1e-9,None),ep))
    report[ep]=float(r); print(f'{ep:20s} final CV RAE={r:.4f}  ({time.time()-t0:.0f}s)',flush=True)
    pt=predict_set(Xi,yt,XTE)
    if sx!=1.0: pt=ctr+sx*(pt-ctr)
    preds[ep]=i_(pt)
print('FINAL MA-RAE = %.4f'%np.mean(list(report.values())),flush=True)
# ---- classification
y=tr.hERG_Tier.values; m=~np.isnan(y); Y=y[m].astype(int); Xi=XTR[m]; fi=fold[m]
PC=dict(objective='multiclass',num_class=3,n_estimators=900,learning_rate=0.03,num_leaves=15,
        min_child_samples=40,subsample=0.8,subsample_freq=1,colsample_bytree=0.3,reg_lambda=1.0,verbose=-1,n_jobs=2)
W=np.array([1,0.9,1.3]); PB=np.zeros((len(Y),3))
for f in range(5):
    v=fi==f; PB[v]=lgb.LGBMClassifier(**PC,random_state=0).fit(Xi[~v],Y[~v]).predict_proba(Xi[v])
mcc=matthews_corrcoef(Y,(PB*W).argmax(1)); report['hERG_Tier_MCC']=float(mcc)
print('hERG_Tier final CV MCC=%.4f'%mcc,flush=True)
pt=lgb.LGBMClassifier(**PC,random_state=0).fit(Xi,Y).predict_proba(XTE)
tier=(pt*W).argmax(1)
# ---- write submissions
reg=pd.DataFrame({'Molecule_Name':te.Molecule_Name,'SMILES':te.SMILES})
for ep in REG: reg[ep]=preds[ep]
cls=pd.DataFrame({'Molecule_Name':te.Molecule_Name,'SMILES':te.SMILES,'hERG_Tier':tier.astype(int)})
reg.to_csv(f'{O}/regression_submission.csv',index=False); cls.to_csv(f'{O}/classification_submission.csv',index=False)
json.dump(report,open(f'{O}/cv_report.json','w'),indent=2)
# ---- validation against the Space's own rules
ok=True
if len(reg)!=2789: print('FAIL rows',len(reg)); ok=False
for ep in REG:
    c=reg[ep]
    if c.isnull().any() or not np.isfinite(c).all(): print('FAIL nan/inf',ep); ok=False
    if ep in LOG and (c<=0).any(): print('FAIL nonpositive',ep); ok=False
    if c.nunique()<=1 or c.std()<0.02*abs(c.mean()): print('FAIL variance',ep); ok=False
    print(f'  {ep:20s} min={c.min():.4g} med={c.median():.4g} max={c.max():.4g} cv={c.std()/abs(c.mean()):.3f}')
print('tier counts',np.bincount(tier,minlength=3),'nunique',cls.hERG_Tier.nunique())
print('VALIDATION', 'PASS' if ok and cls.hERG_Tier.nunique()>1 else 'FAIL')
