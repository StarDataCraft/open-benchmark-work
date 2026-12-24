import json, urllib.request, os, sys
B='https://huggingface.co/datasets/frontieror/FrontierOR'
def api(p):
    return json.load(urllib.request.urlopen(f'{B.replace("datasets/","api/datasets/")}/tree/main/{p}?recursive=true', timeout=60))
def get(path, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out) and os.path.getsize(out)>0: return
    urllib.request.urlretrieve(f'{B}/resolve/main/{path}', out)
for slug in sys.argv[1:]:
    files=[x for x in api(f'tasks/{slug}') if x['type']=='file']
    want=[]
    for x in files:
        p=x['path']; base=p.split('/')[-1]
        if '/' not in p.split(f'{slug}/')[1]:           # top-level files
            want.append(x)
        elif base in ('tiny_instance.json','large_instance_1.json','tiny_solution.json',
                      'large_solution_1.json','tiny_feasi_result.json','large_feasi_result_1.json',
                      'large_log_1.jsonl','tiny_log.jsonl'):
            want.append(x)
    tot=0
    for x in want:
        get(x['path'], x['path'].replace('tasks/',''))
        tot+=x.get('size',0)
    print(f'{slug:16s} {len(want):2d} files, {tot/1e6:6.2f} MB')
