#!/bin/bash
# Pre-flight for one problem: run its entry point exactly as the grader does, at several
# budgets, and score each with the problem's own checker.
#
# The short budgets are the point. A larger private instance looks, from inside the
# solver, exactly like a shorter budget on a small one -- and that single test is what
# exposed both solvers that were silently scoring zero on every private instance while
# scoring about 1.0 on the public one at the full 60 s.
cd "$(dirname "$0")"; ROOT=$PWD
p=$1; shift
inst=${1:-data/$p/instance/large_instance_1.json}
for LIM in 6 10 25 60; do
  out=/tmp/pf_${p}_${LIM}.json
  s=$(date +%s.%N)
  ( cd submission/$p && timeout $((LIM+15)) python3 solve.py --problem "$p" \
      --instance "$ROOT/$inst" --output "$out" --time-limit $LIM >/dev/null 2>&1 )
  rc=$?; e=$(date +%s.%N)
  chk=data/$p/feasibility_check.py
  v="(no checker)"
  if [ -f "$chk" ]; then
    ( cd data/$p && python3 feasibility_check.py --instance_path "../../$inst" \
        --solution_path "$out" --result_path /tmp/pf_res.json >/dev/null 2>&1 )
    v=$(python3 -c "
import json
try:
    r=json.load(open('/tmp/pf_res.json'))
    o=r.get('computed_objective_value')
    print('feasible=%-5s obj=%s %s'%(r['feasible'],o,(r['violations'] or [''])[0][:45]))
except Exception: print('checker did not run')" 2>/dev/null)
  fi
  w=$(echo "$e-$s"|bc)
  over=$(python3 -c "print('OVER LIMIT' if $w > $LIM else '')")
  printf '  %-15s limit=%2ds wall=%5.1fs exit=%-3d %s %s\n' "$p" "$LIM" "$w" "$rc" "$v" "$over"
done
