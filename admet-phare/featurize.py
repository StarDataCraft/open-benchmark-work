import os, sys, numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
D='/home/claude/phare/data'; C='/home/claude/phare/cache'
tr=pd.read_csv(f'{D}/pharebio-challenge-TRAIN.csv'); te=pd.read_csv(f'{D}/pharebio-challenge-TEST-BLINDED.csv')
raw=pd.read_csv(f'{D}/pharebio-challenge-TRAIN_raw.csv')
allsmi=pd.concat([tr[['Molecule_Name','SMILES']],te[['Molecule_Name','SMILES']]],ignore_index=True)
allsmi['is_test']=[0]*len(tr)+[1]*len(te)
mg=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,countSimulation=False)
mg3=rdFingerprintGenerator.GetMorganGenerator(radius=3,fpSize=1024)
dnames=[d[0] for d in Descriptors._descList]
calc=[d[1] for d in Descriptors._descList]
rows_d=[];rows_m=[];rows_m3=[];rows_k=[];ok=[];scaf=[]
from rdkit.Chem.Scaffolds import MurckoScaffold
for i,s in enumerate(allsmi.SMILES):
    m=Chem.MolFromSmiles(s)
    if m is None:
        ok.append(False); rows_d.append([np.nan]*len(calc)); rows_m.append(np.zeros(2048,np.int16))
        rows_m3.append(np.zeros(1024,np.int16)); rows_k.append(np.zeros(167,np.int8)); scaf.append(''); continue
    ok.append(True)
    v=[]
    for f in calc:
        try: v.append(f(m))
        except Exception: v.append(np.nan)
    rows_d.append(v)
    rows_m.append(np.array(mg.GetCountFingerprintAsNumPy(m),dtype=np.int16))
    rows_m3.append(np.array(mg3.GetCountFingerprintAsNumPy(m),dtype=np.int16))
    rows_k.append(np.array(MACCSkeys.GenMACCSKeys(m),dtype=np.int8))
    try: scaf.append(MurckoScaffold.MurckoScaffoldSmiles(mol=m,includeChirality=False))
    except Exception: scaf.append('')
    if i%1500==0: print('…',i,flush=True)
Xd=pd.DataFrame(rows_d,columns=[f'd_{n}' for n in dnames])
Xm=pd.DataFrame(np.vstack(rows_m),columns=[f'm2_{i}' for i in range(2048)])
Xm3=pd.DataFrame(np.vstack(rows_m3),columns=[f'm3_{i}' for i in range(1024)])
Xk=pd.DataFrame(np.vstack(rows_k),columns=[f'k_{i}' for i in range(167)])
meta=allsmi.copy(); meta['ok']=ok; meta['scaffold']=scaf
X=pd.concat([Xd,Xm,Xm3,Xk],axis=1).astype(np.float32)
X=X.replace([np.inf,-np.inf],np.nan)
# drop all-constant / all-nan columns
keep=[c for c in X.columns if X[c].notna().any() and X[c].nunique(dropna=True)>1]
X=X[keep]
print('parsed ok',sum(ok),'of',len(ok),'| X',X.shape)
X.to_parquet(f'{C}/X.parquet'); meta.to_parquet(f'{C}/meta.parquet')
tr.to_parquet(f'{C}/train.parquet'); te.to_parquet(f'{C}/test.parquet'); raw.to_parquet(f'{C}/raw.parquet')
print('saved')
