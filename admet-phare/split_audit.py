import pandas as pd, numpy as np
C='/home/claude/phare/cache'
meta=pd.read_parquet(f'{C}/meta.parquet')
tr=meta[meta.is_test==0]; te=meta[meta.is_test==1]
st,se=set(tr.scaffold)-{''}, set(te.scaffold)-{''}
print('train scaffolds',len(st),'test scaffolds',len(se),'shared',len(st&se))
print('test cmpds whose scaffold appears in train: %.1f%%'%(100*te.scaffold.isin(st).mean()))
print('train cmpds whose scaffold appears in test: %.1f%%'%(100*tr.scaffold.isin(se).mean()))
print('empty scaffold (acyclic) train',(tr.scaffold=='').sum(),'test',(te.scaffold=='').sum())
# nearest-neighbour Tanimoto from test to train, on Morgan bits
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
g=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
fp=lambda s: g.GetFingerprint(Chem.MolFromSmiles(s))
ftr=[fp(s) for s in tr.SMILES]; fte=[fp(s) for s in te.SMILES]
mx=np.array([max(DataStructs.BulkTanimotoSimilarity(f,ftr)) for f in fte])
print('test->train max Tanimoto: mean %.3f med %.3f  >=0.9: %.1f%%  >=0.7: %.1f%%  <0.4: %.1f%%'%(
  mx.mean(),np.median(mx),100*(mx>=.9).mean(),100*(mx>=.7).mean(),100*(mx<.4).mean()))
# same stat train->train (leave-one-out) for reference
mxt=np.array([sorted(DataStructs.BulkTanimotoSimilarity(f,ftr))[-2] for f in ftr[:1500]])
print('train->train(LOO,1500) max Tanimoto: mean %.3f med %.3f >=0.9: %.1f%%'%(mxt.mean(),np.median(mxt),100*(mxt>=.9).mean()))
np.save(f'{C}/test_maxtan.npy',mx)
