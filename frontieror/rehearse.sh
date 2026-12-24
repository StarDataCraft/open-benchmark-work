#!/bin/bash
# Mimic the scoring sandbox: run each solve.py from its own folder with the exact CLI the
# grader uses, 60 s limit, then score the output with that problem's own checker.
# A run still going at the limit scores zero, so wall time is reported and must stay under.
cd "$(dirname "$0")"; ROOT=$PWD
for p in "$@"; do
  for inst in data/$p/instance/*.json; do
    name=$(basename "$inst" .json)
    out=/tmp/reh_${p}_${name}.json
    s=$(date +%s.%N)
    ( cd submission/$p && timeout 75 python3 solve.py --problem $p --instance "$ROOT/$inst" \
        --output "$out" --time-limit 60 >/dev/null 2>&1 )
    rc=$?; e=$(date +%s.%N)
    chk=data/$p/feasibility_check.py
    if [ -f "$chk" ]; then
      ( cd data/$p && python3 feasibility_check.py --instance_path "instance/$name.json" \
          --solution_path "$out" --result_path /tmp/res_${p}_${name}.json >/dev/null 2>&1 )
      v=$(python3 -c "
import json;r=json.load(open('/tmp/res_${p}_${name}.json'))
print('%s obj=%s %s'%(r['feasible'],r.get('computed_objective_value'),(r['violations'] or [''])[0][:60]))" 2>/dev/null)
    else v="(no local checker)"; fi
    printf '%-16s %-18s exit=%d wall=%5.1fs  %s\n' "$p" "$name" "$rc" "$(echo "$e-$s"|bc)" "$v"
  done
done
