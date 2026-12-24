"""Local feasibility check for the last-mile shuttle problem, written from its statement."""
import json, sys

def check(d, sol):
    M=int(d['fleet_size']); cap=int(d['capacity']); ww=int(d['wait_weight']); rw=int(d['ride_weight'])
    last=int(d['last_departure']); routes=d['routes']; J=len(d['arrivals'][0]['counts'])
    rel=[[0]*(last+1) for _ in range(J)]
    for a in d['arrivals']:
        t=int(a['time'])
        assert 0<=t<=last, 'arrival outside horizon'
        for j,q in enumerate(a['counts']): rel[j][t]+=int(q)
    trips=sorted(sol['trips'], key=lambda x:x['departure'])
    free=[0]*M; avail=[row[:] for row in rel]; obj=0
    for tr in trips:
        v,t,r,board=tr['vehicle'],tr['departure'],tr['route'],tr['board']
        assert 0<=v<M, 'bad vehicle id'
        assert 0<=t<=last, 'departure outside [0,last_departure]'
        assert 0<=r<len(routes), 'bad route id'
        rt=routes[r]
        assert len(board)==len(rt['stops']), 'board length must match the route'
        assert all(isinstance(x,int) and x>=0 for x in board), 'board must be nonnegative ints'
        tot=sum(board)
        assert 1<=tot<=cap, 'each trip carries 1..capacity passengers'
        assert free[v]<=t, 'vehicle %d is still out at minute %d'%(v,t)
        free[v]=t+int(rt['duration'])
        for p,q in enumerate(board):
            s=rt['stops'][p]; left=q
            for a in range(t+1):            # only riders already released may board
                take=min(left, avail[s][a])
                avail[s][a]-=take; left-=take
                obj+=ww*(t-a)*take + rw*int(rt['ride_times'][p])*take
                if left==0: break
            assert left==0, 'boarded riders for stop %d not yet released'%s
    for j in range(J):
        assert sum(avail[j])==0, 'not all passengers boarded by last_departure (stop %d)'%j
    rep=sol['objective_value']
    assert abs(rep-obj)<1e-9, 'reported %s != recomputed %s'%(rep,obj)
    return obj

if __name__=='__main__':
    d=json.load(open(sys.argv[1])); s=json.load(open(sys.argv[2]))
    print('feasible, objective =', check(d,s))
