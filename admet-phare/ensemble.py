import numpy as np, pandas as pd, lightgbm as lgb, warnings, time
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from common import *
warnings.filterwarnings('ignore')
C='/home/claude/phare/cache'
Xtr,Xte,tr,te,raw,meta=load(); fold=folds()
sim=np.load(f'{C}/sim_train.npy').astype(np.float32)
cols=np.array(Xtr.columns); dmask=np.array([c.startswith('d_') for c in cols])
E=dict(objective='regression_l1',n_estimators=1800,learning_rate=0.015,num_leaves=15,
       min_child_samples=40,subsample=0.8,subsample_freq=1,colsample_bytree=0.3,
       reg_lambda=1.0,verbose=-1,n_jobs=2,random_state=0)
def knn_pred(simsub,ytrain,ks=(10,)):
    # weighted median of k nearest by Tanimoto
    out={}
    idx=np.argsort(-simsub,axis=1)
    for k in ks:
        top=idx[:,:k]
        out[k]=np.array([np.median(ytrain[r]) for r in top])
    return out
store={}
for ep in REG:
    y_lin=tr[ep].values; m=~np.isnan(y_lin); y=to_scored(y_lin[m],ep)
    fi=fold[m]; idxm=np.where(m)[0]
    Xi=Xtr.values[m]; Xd=Xtr.values[np.ix_(m,dmask)]
    pk={k:np.zeros(len(y)) for k in (5,10,25)}; ph=np.zeros(len(y)); pe=np.zeros(len(y))
    t0=time.time()
    for f in range(5):
        v=fi==f; t=~v
        s=sim[np.ix_(idxm[v],idxm[t])]
        kp=knn_pred(s,y[t],ks=(5,10,25))
        for k in kp: pk[k][v]=kp[k]
        hb=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),HuberRegressor(alpha=1e-3,max_iter=400))
        hb.fit(Xd[t],y[t]); ph[v]=hb.predict(Xd[v])
        pe[v]=lgb.LGBMRegressor(**E).fit(Xi[t],y[t]).predict(Xi[v])
    base={'lgbE':pe,'huber':ph,**{f'knn{k}':pk[k] for k in pk}}
    try: base['lgbA']=np.load(f'{C}/p_{ep}_all_A_base.npy')
    except Exception: pass
    print(f'--- {ep}  ({time.time()-t0:.0f}s)')
    for n,p in base.items(): print(f'    {n:8s} RAE={rae(y,p):.4f}')
    # greedy forward blend with replacement, optimising RAE on OOF
    names=list(base); M=np.vstack([base[n] for n in names])
    cur=np.zeros(len(y)); w=np.zeros(len(names)); tot=0
    for step in range(25):
        bi,bs=None,rae(y,cur/max(tot,1)) if tot else 1e9
        for i in range(len(names)):
            cand=(cur+M[i])/(tot+1); s=rae(y,cand)
            if s<bs: bs,bi=s,i
        if bi is None: break
        cur=cur+M[bi]; tot+=1; w[bi]+=1
    bl=cur/tot
    print(f'    {"BLEND":8s} RAE={rae(y,bl):.4f}  weights={ {names[i]:int(w[i]) for i in range(len(names)) if w[i]} }')
    store[ep]=dict(y=y,base=base,w=w,names=names,blend=bl,rae=rae(y,bl),solo=rae(y,pe))
np.save(f'{C}/ens_summary.npy',np.array([[store[e]['solo'],store[e]['rae']] for e in REG]))
a=np.array([[store[e]['solo'],store[e]['rae']] for e in REG])
print(f'\nMACRO  lgbE-only={a[:,0].mean():.4f}   BLEND={a[:,1].mean():.4f}')
import pickle; pickle.dump({e:{k:v for k,v in store[e].items() if k!='base'} for e in REG},open(f'{C}/ens.pkl','wb'))
