"""Score a solver exactly as the challenge does: official feasibility checker,
then the ratio of the objective to the frozen Gurobi reference."""
import json, subprocess, sys, time, os, tempfile
DATA='/home/claude/frontieror/data'
def load(task, inst):
    p=f'{DATA}/{task}/instance/{inst}_instance.json' if inst=='tiny' else f'{DATA}/{task}/instance/{inst}.json'
    return json.load(open(p))
def reference(task, inst):
    p=f'{DATA}/{task}/gurobi_solution/tiny_solution.json' if inst=='tiny' else f'{DATA}/{task}/gurobi_solution/{inst.replace("instance","solution")}.json'
    d=json.load(open(p)); return d['objective_value'], d.get('status'), d.get('gap'), d.get('runtime')
def check(task, inst, solution):
    """Run the task's own feasibility_check.py, as the organisers do."""
    tmp=tempfile.mkdtemp()
    sp=os.path.join(tmp,'sol.json'); rp=os.path.join(tmp,'res.json')
    json.dump(solution, open(sp,'w'))
    ip=f'{DATA}/{task}/instance/tiny_instance.json' if inst=='tiny' else f'{DATA}/{task}/instance/{inst}.json'
    r=subprocess.run([sys.executable, f'{DATA}/{task}/feasibility_check.py',
                      '--instance_path', ip, '--solution_path', sp, '--result_path', rp],
                     capture_output=True, text=True, timeout=300)
    if not os.path.exists(rp):
        return {'feasible': False, 'error': (r.stderr or r.stdout)[-400:]}
    return json.load(open(rp))
def evaluate(task, inst, solve_fn, time_limit=None):
    data=load(task, inst)
    t0=time.time(); sol=solve_fn(data, time_limit); el=time.time()-t0
    res=check(task, inst, sol)
    ref,status,gap,rt = reference(task, inst)
    obj=sol.get('objective_value')
    ok=bool(res.get('feasible'))
    ratio = (obj/ref) if (ok and ref) else None
    return dict(task=task, inst=inst, feasible=ok, objective=obj, reference=ref,
                ratio=ratio, seconds=round(el,2), gurobi_status=status,
                gurobi_gap=gap, gurobi_runtime=rt,
                violations=res.get('violated_constraints') or res.get('error'))
