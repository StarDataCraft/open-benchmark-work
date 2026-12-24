import json,random,sys
def gen(T=180,J=20,R=30,M=10,cap=12,seed=0):
    r=random.Random(seed); routes=[]
    for _ in range(R):
        k=r.randint(1,4); stops=r.sample(range(J),k); rt=[]; c=0
        for _ in stops: c+=r.randint(3,9); rt.append(c)
        routes.append(dict(stops=stops,ride_times=rt,duration=c+r.randint(4,12)))
    arr=[dict(time=t,counts=[r.randint(0,3) if r.random()<0.4 else 0 for _ in range(J)])
         for t in range(0,T-10,r.randint(6,10))]
    return dict(fleet_size=M,capacity=cap,wait_weight=2,ride_weight=1,last_departure=T,
                arrivals=arr,routes=routes)
json.dump(gen(seed=int(sys.argv[2])),open(sys.argv[1],'w'))
