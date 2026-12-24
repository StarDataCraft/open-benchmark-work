#!/usr/bin/env python3
"""Entry point. The grader runs, from a read-only folder with no network:

   python solve.py --problem SLUG --instance in.json --output out.json --time-limit 60

Two rules decide whether a run scores at all, and both are learned the hard way:
  - a run still going when the limit hits scores zero, even if it already wrote its answer;
  - an output missing or truncating a required field is rejected outright, so a worse
    complete answer always beats a better partial one.
"""
import argparse, json, os, sys, time

SAFETY = 4.0          # seconds kept back for loading, writing and interpreter exit

def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument('--problem'); ap.add_argument('--instance', required=True)
    ap.add_argument('--output', required=True); ap.add_argument('--time-limit', type=float, default=60.0)
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    with open(a.instance) as f:
        data = json.load(f)
    import solver as S
    budget = max(1.0, a.time_limit - SAFETY - (time.time() - t0))
    try:
        sol = S.solve(data, budget)
    except Exception:
        sol = None
    if not isinstance(sol, dict):
        sol = S.fallback(data) if hasattr(S, 'fallback') else {}
    sol = {k: v for k, v in sol.items() if not k.startswith('_')}
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    with open(a.output, 'w') as f:
        json.dump(sol, f)
    sys.exit(0)

if __name__ == '__main__':
    main()
