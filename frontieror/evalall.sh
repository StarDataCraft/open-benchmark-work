#!/bin/bash
# Run one problem's entry point on every public instance, exactly as the grader would,
# and score each against its frozen reference.
cd "$(dirname "$0")"; ROOT=$PWD; p=$1; LIM=${2:-60}
for inst in data/$p/instance/large_instance_*.json; do
  k=$(basename "$inst" .json); idx=${k##*_}
  out=/tmp/ea_${p}_${idx}.json; s=$(date +%s.%N)
  ( cd submission/$p && timeout $((LIM+15)) python3 solve.py --problem $p --instance "$ROOT/$inst" \
      --output "$out" --time-limit $LIM >/dev/null 2>&1 )
  rc=$?; e=$(date +%s.%N)
  ( cd data/$p && python3 feasibility_check.py --instance_path "instance/$k.json" \
      --solution_path "$out" --result_path /tmp/ea_res.json >/dev/null 2>&1 )
  python3 - "$p" "$k" "$rc" "$(echo "$e-$s"|bc)" "$out" <<'PY'
import json,sys,os
p,k,rc,wall,out=sys.argv[1:6]
try: feas=json.load(open('/tmp/ea_res.json'))['feasible']
except Exception: feas=None
ref=None
rp='data/%s/gurobi_solution/%s.json'%(p,k.replace('instance','solution').replace('large_solution_','large_solution_'))
cand=[rp,'data/%s/gurobi_solution/large_solution_%s.json'%(p,k.split('_')[-1])]
for c in cand:
    if os.path.exists(c): ref=json.load(open(c)).get('objective_value'); break
try: ours=json.load(open(out)).get('objective_value')
except Exception: ours=None
MAX={'fischetti1998'}
sc=None
if feas and ours and ref: sc = ours/ref if p in MAX else ref/ours
print('  %-14s %-18s exit=%s wall=%5.1fs feasible=%-5s ours=%-12s ref=%-12s score=%s'%(
  p,k,rc,float(wall),feas,
  ('%.2f'%ours) if ours is not None else '-', ('%.2f'%ref) if ref else '-',
  ('%.4f'%sc) if sc else '-'))
PY
done
