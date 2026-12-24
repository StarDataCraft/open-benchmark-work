#!/usr/bin/env python3
"""Entry point: the sandbox runs this as
   python solve.py --problem SLUG --instance in.json --output out.json --time-limit 60
Finish under the limit: a run still going when the limit hits scores zero even if it has
already written its solution, so the solver gets the limit minus a safety margin."""
import argparse, json, os, sys, time

SAFETY = 4.0        # seconds kept back for loading, writing and interpreter exit
SAFETY_FRAC = 0.15    # ...but never more than this share of a small budget

def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument('--problem'); ap.add_argument('--instance', required=True)
    ap.add_argument('--output', required=True); ap.add_argument('--time-limit', type=float, default=60.0)
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    with open(a.instance) as f:
        data = json.load(f)
    import solve_fischetti1998_nb as S
    keep = min(SAFETY, SAFETY_FRAC * a.time_limit)
    budget = max(1.0, a.time_limit - keep - (time.time() - t0))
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
