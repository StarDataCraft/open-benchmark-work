import json, random
def gen(T=4,N=2,seed=0,H=3,cold=40,dmax=4):
    r=random.Random(seed)
    items=[]
    for j in range(N):
        items.append(dict(initial=[0]*(H-1)+[r.randint(0,2)],pack=2,volume=1,supplier=j%2,
            lead=1,minimum=1,regular=3,express=6,hold=1,expire=2,lost=12))
    return dict(days=T,cold_capacity=cold,regular_capacity=[30]*T,express_capacity=[12]*T,
        express_days=max(1,T//3),express_fee=2,
        suppliers=[dict(fee=2,threshold=3,rebate=1),dict(fee=1,threshold=2,rebate=1)][:max(1,min(2,N))],
        items=items,
        demand=[[r.randint(0,dmax) for _ in range(N)] for _ in range(2*((1<<T)-1))])
if __name__=='__main__':
    import sys
    json.dump(gen(T=int(sys.argv[1]),N=int(sys.argv[2]),seed=int(sys.argv[3])),open(sys.argv[4],'w'))
