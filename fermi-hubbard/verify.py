import numpy as np, json
from hubbard import hop_matrix, states
from scipy.sparse import kron, identity, csr_matrix
from scipy.sparse.linalg import eigsh

def E(rows_,cols_,U,nup,ndn,t=1.0,dense=False):
    n=rows_*cols_; bonds=[]
    for r in range(rows_):
        for c in range(cols_):
            i=r*cols_+c
            if c+1<cols_: bonds.append((i,r*cols_+c+1))
            if r+1<rows_: bonds.append((i,(r+1)*cols_+c))
    Hu,su=hop_matrix(n,nup,bonds,t); Hd,sd=hop_matrix(n,ndn,bonds,t)
    Du,Dd=len(su),len(sd)
    H=kron(Hu,identity(Dd,format='csr'),format='csr')+kron(identity(Du,format='csr'),Hd,format='csr')
    diag=np.zeros(Du*Dd); ad=np.array(sd)
    for a in range(Du):
        cnt=np.array([bin(x).count('1') for x in (np.array(su)[a]&ad)])
        diag[a*Dd:(a+1)*Dd]=U*cnt
    H=H+csr_matrix((diag,(np.arange(Du*Dd),np.arange(Du*Dd))),shape=(Du*Dd,Du*Dd))
    if dense or Du*Dd<=1500: return float(np.linalg.eigvalsh(H.toarray())[0])
    return float(eigsh(H,k=1,which='SA',tol=0,maxiter=50000)[0][0])

print("--- 3x3 U=4: scan all Sz sectors at N=9 (half filling)")
best=None
for nup in range(0,10):
    ndn=9-nup
    if ndn<0 or ndn>9: continue
    if nup<ndn: continue
    e=E(3,3,4.0,nup,ndn)
    print(f"   Nup={nup} Ndn={ndn}  Sz={(nup-ndn)/2:+.1f}  E={e:.10f}")
    if best is None or e<best[0]: best=(e,nup,ndn)
print("   lowest at half filling:",best)

print("--- 2x4 U=4: Sz scan at N=8")
for nup in range(4,9):
    ndn=8-nup
    if ndn<0: continue
    print(f"   Nup={nup} Ndn={ndn}  E={E(2,4,4.0,nup,ndn):.10f}")

print("--- 3x3 Lanczos reproducibility (3 runs, k=3)")
for seed in range(3):
    n=9; bonds=[]
    for r in range(3):
        for c in range(3):
            i=r*3+c
            if c+1<3: bonds.append((i,r*3+c+1))
            if r+1<3: bonds.append((i,(r+1)*3+c))
    Hu,su=hop_matrix(9,5,bonds,1.0); Hd,sd=hop_matrix(9,4,bonds,1.0)
    Du,Dd=len(su),len(sd)
    H=kron(Hu,identity(Dd,format='csr'),format='csr')+kron(identity(Du,format='csr'),Hd,format='csr')
    diag=np.zeros(Du*Dd); ad=np.array(sd)
    for a in range(Du):
        diag[a*Dd:(a+1)*Dd]=4.0*np.array([bin(x).count('1') for x in (np.array(su)[a]&ad)])
    H=H+csr_matrix((diag,(np.arange(Du*Dd),np.arange(Du*Dd))),shape=(Du*Dd,Du*Dd))
    rng=np.random.default_rng(seed); v0=rng.standard_normal(Du*Dd)
    w=eigsh(H,k=3,which='SA',v0=v0,tol=0,maxiter=50000)[0]
    print(f"   seed{seed}: {w[0]:.12f} (next: {w[1]:.10f}, {w[2]:.10f})")
