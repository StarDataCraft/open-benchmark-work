import numpy as np, stim
def dem_to_matrices(dem):
    """Return H (dets x errs, uint8), L (errs,), p (errs,) from a DEM."""
    dem = dem.flattened()
    nd = dem.num_detectors
    cols=[]; Ls=[]; ps=[]
    for ins in dem:
        if ins.type != 'error': continue
        p = ins.args_copy()[0]
        dets=set(); obs=0
        for t in ins.targets_copy():
            if t.is_relative_detector_id(): dets ^= {t.val}
            elif t.is_logical_observable_id(): obs ^= 1
            elif t.is_separator(): pass
        cols.append(dets); Ls.append(obs); ps.append(p)
    ne=len(cols)
    H=np.zeros((nd,ne),dtype=np.uint8)
    for j,ds in enumerate(cols):
        for i in ds: H[i,j]=1
    return H, np.array(Ls,dtype=np.uint8), np.array(ps,dtype=float)
def merge_duplicate_columns(H,L,p):
    """Merge identical (column, observable) mechanisms: p_merged = p1*(1-p2)+p2*(1-p1)."""
    key={}
    for j in range(H.shape[1]):
        k=(H[:,j].tobytes(), int(L[j]))
        key.setdefault(k,[]).append(j)
    cols=[];Ls=[];ps=[]
    for (hb,l),idx in key.items():
        pm=0.0
        for j in idx: pm = pm*(1-p[j]) + p[j]*(1-pm)
        cols.append(np.frombuffer(hb,dtype=np.uint8)); Ls.append(l); ps.append(pm)
    return np.array(cols).T.copy(), np.array(Ls,dtype=np.uint8), np.array(ps)
