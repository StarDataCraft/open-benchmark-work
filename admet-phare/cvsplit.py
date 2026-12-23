import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
C='/home/claude/phare/cache'
meta=pd.read_parquet(f'{C}/meta.parquet'); tr=meta[meta.is_test==0].reset_index(drop=True)
g=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
B=np.zeros((len(tr),2048),dtype=np.uint8)
for i,s in enumerate(tr.SMILES):
    B[i]=np.frombuffer(bytes(g.GetFingerprint(Chem.MolFromSmiles(s)).ToBitString(),'ascii'),dtype=np.uint8)-48
Bf=B.astype(np.float32); pop=Bf.sum(1)
inter=Bf@Bf.T
sim=inter/(pop[:,None]+pop[None,:]-inter+1e-9)
np.fill_diagonal(sim,0.0)
print('sim matrix',sim.shape, 'mean max self-sim %.3f'%sim.max(1).mean())
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
d=1.0-sim; np.fill_diagonal(d,0.0)
Z=linkage(squareform(d,checks=False),method='average')
for thr in (0.55,0.6,0.65,0.7,0.75,0.8):
    cl=fcluster(Z,t=thr,criterion='distance')
    print(f'thr={thr} clusters={cl.max()} largest={np.bincount(cl).max()}')
np.save(f'{C}/sim_train.npy',sim.astype(np.float16))
np.save(f'{C}/Z.npy',Z)
