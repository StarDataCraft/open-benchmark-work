import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
C='/home/claude/phare/cache'
X=pd.read_parquet(f'{C}/X.parquet'); meta=pd.read_parquet(f'{C}/meta.parquet')
tr=pd.read_parquet(f'{C}/train.parquet'); raw=pd.read_parquet(f'{C}/raw.parquet')
ntr=len(tr)
extra=raw[~raw.Molecule_Name.isin(tr.Molecule_Name)]
print('raw-only compounds:',len(extra)); print(extra[['Molecule_Name','SMILES']].to_string())
cols=list(X.columns)
mg=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048,countSimulation=False)
mg3=rdFingerprintGenerator.GetMorganGenerator(radius=3,fpSize=1024)
dn=[d[0] for d in Descriptors._descList]; cf=[d[1] for d in Descriptors._descList]
rows=[]
for s in extra.SMILES:
    m=Chem.MolFromSmiles(s); d={}
    if m is None: rows.append({c:np.nan for c in cols}); continue
    for n,f in zip(dn,cf):
        try: d[f'd_{n}']=f(m)
        except Exception: d[f'd_{n}']=np.nan
    a=mg.GetCountFingerprintAsNumPy(m); b=mg3.GetCountFingerprintAsNumPy(m); k=np.array(MACCSkeys.GenMACCSKeys(m))
    for i,v in enumerate(a): d[f'm2_{i}']=v
    for i,v in enumerate(b): d[f'm3_{i}']=v
    for i,v in enumerate(k): d[f'k_{i}']=v
    rows.append({c:d.get(c,0.0) for c in cols})
Xe=pd.DataFrame(rows,columns=cols).astype(np.float32).replace([np.inf,-np.inf],np.nan)
# raw-aligned matrix: train rows in train order, then extras
idx={n:i for i,n in enumerate(tr.Molecule_Name)}
Xtr=X.iloc[:ntr].reset_index(drop=True)
order=[]; src=[]
for n in raw.Molecule_Name:
    if n in idx: order.append(idx[n]); src.append('t')
    else: order.append(-1); src.append('e')
Xraw=np.zeros((len(raw),len(cols)),np.float32)
ei=0
for i,(o,s) in enumerate(zip(order,src)):
    if s=='t': Xraw[i]=Xtr.values[o]
    else: Xraw[i]=Xe.values[ei]; ei+=1
pd.DataFrame(Xraw,columns=cols).to_parquet(f'{C}/Xraw.parquet')
# fold id for raw rows: inherit train fold; extras get fold from nearest cluster -> assign round-robin
np.save(f'{C}/raw_isextra.npy',np.array([s=='e' for s in src]))
np.save(f'{C}/raw_trainidx.npy',np.array(order))
print('Xraw saved',Xraw.shape,'extras',ei)
