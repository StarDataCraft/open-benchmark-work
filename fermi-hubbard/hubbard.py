import numpy as np, itertools, json
from scipy.sparse import csr_matrix, kron, identity
from scipy.sparse.linalg import eigsh

def states(n, k):
    out=[]
    for c in itertools.combinations(range(n), k):
        s=0
        for i in c: s|=1<<i
        out.append(s)
    return sorted(out)

def hop_matrix(n, k, bonds, t):
    """Single-spin-species hopping matrix in the k-particle sector."""
    st=states(n,k); idx={s:i for i,s in enumerate(st)}; D=len(st)
    rows=[];cols=[];vals=[]
    for a,s in enumerate(st):
        for (i,j) in bonds:
            for (p,q) in ((i,j),(j,i)):
                if (s>>q)&1 and not (s>>p)&1:
                    s2=(s & ~(1<<q)) | (1<<p)
                    # fermionic sign: count occupied between p and q
                    lo,hi=min(p,q),max(p,q)
                    mask=((1<<hi)-1) ^ ((1<<(lo+1))-1)
                    sign=-1.0 if bin(s & mask).count('1')%2 else 1.0
                    rows.append(idx[s2]); cols.append(a); vals.append(-t*sign)
    return csr_matrix((vals,(rows,cols)),shape=(D,D)), st

def ground_energy(rows_, cols_, U, t=1.0):
    n=rows_*cols_
    bonds=[]
    for r in range(rows_):
        for c in range(cols_):
            i=r*cols_+c
            if c+1<cols_: bonds.append((i, r*cols_+c+1))
            if r+1<rows_: bonds.append((i, (r+1)*cols_+c))
    nup=(n+1)//2; ndn=n//2
    Hu,su=hop_matrix(n,nup,bonds,t); Hd,sd=hop_matrix(n,ndn,bonds,t)
    Du,Dd=len(su),len(sd)
    H = kron(Hu, identity(Dd,format='csr'), format='csr') + kron(identity(Du,format='csr'), Hd, format='csr')
    # interaction: diagonal
    diag=np.zeros(Du*Dd)
    au=np.array(su); ad=np.array(sd)
    for a in range(Du):
        both=(au[a] & ad)  # bitwise and with all down states
        cnt=np.array([bin(x).count('1') for x in both])
        diag[a*Dd:(a+1)*Dd]=U*cnt
    H=H+csr_matrix((diag,(np.arange(Du*Dd),np.arange(Du*Dd))),shape=(Du*Dd,Du*Dd))
    D=Du*Dd
    if D<=1200:
        e=np.linalg.eigvalsh(H.toarray()); return float(e[0]), D, nup, ndn
    e=eigsh(H,k=1,which='SA',maxiter=20000,tol=0)[0][0]
    return float(e), D, nup, ndn

if __name__=="__main__":
    # analytic check: 2-site Hubbard at half filling E0=(U-sqrt(U^2+16t^2))/2
    for U in (4.0,8.0,12.0):
        e,_,_,_=ground_energy(1,2,U); ref=(U-np.sqrt(U*U+16))/2
        print(f"check 1x2 U={U}: ED={e:.10f} analytic={ref:.10f} diff={abs(e-ref):.2e}")
    sysf=json.load(open('/home/claude/oqc/data/qsim/systems.json'))
    res={}
    import time
    for sid,s in sysf['systems'].items():
        r,c=s['lattice']; t0=time.time()
        e,D,nu,nd=ground_energy(r,c,s['U_over_t'],s['t'])
        res[sid]=e
        print(f"{sid:14s} {r}x{c} U={s['U_over_t']:<5} dim={D:<7d} Nup={nu} Ndn={nd}  E0={e:.10f}  ({time.time()-t0:.1f}s)",flush=True)
    json.dump(res,open('/home/claude/oqc/src/energies.json','w'),indent=1)
