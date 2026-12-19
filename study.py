"""Single experiments, sweeps, paired comparisons, and hardware trend check."""
import argparse
import csv
import json
import math
import random
from statistics import mean, median
from pathlib import Path
import atlas as a

def interval(values, rng):
    if min(values)==max(values):
        return [values[0]]*2
    n = len(values)
    boot = sorted(sum(rng.choices(values,k=n))/n for _ in range(2000))
    return [boot[49],boot[1949]]

def sweep(c,output):
    rows = []
    summary = []
    rng = random.Random(247)
    for variant,overrides in c['variants'].items():
        m = a.Machine(**(c['machine']|overrides))
        for name in c['workloads']:
            gains = {p:[] for p in a.POLICIES[1:]}
            seeds = c['seeds'] if name in ('scatter','mixed','phase','barrier') else [0]
            for seed in seeds:
                grid = a.workload(name,m,seed,**c['geometry'])
                for p in a.POLICIES:
                    r = a.simulate(grid,m,p)
                    rows.append(dict(variant=variant,workload=name,seed=seed,policy=p,**r))
                    if p=='rr':
                        base = r
                    else:
                        for key in ('instructions','requested_bytes','sectors','lane_ops'):
                            assert base[key]==r[key]
                        gains[p].append(100*(1-r['cycles']/base['cycles']))
            for p,values in gains.items():
                lo,hi = interval(values,rng)
                summary.append(dict(variant=variant,workload=name,policy=p,n=len(values),
                                    saved_pct=mean(values),low=lo,high=hi))
        print(variant,len(rows),flush=True)
    for path,data in [('runs.csv',rows),('paired.csv',summary)]:
        with (output/path).open('w',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in data for k in row)),restval=0)
            w.writeheader()
            w.writerows(data)

def trend(c,output):
    m = a.Machine(**c['machine'])
    g = json.loads((output/'gpu.json').read_text())
    hardware = [g['median_ms'][str(i)] for i in range(1,9)]
    model = [a.simulate(a.workload('stride'+str(i),m,**c['geometry']),m)['cycles'] for i in range(1,9)]
    pairs = [(hardware[i]/hardware[0],model[i]/model[0]) for i in range(8)]
    error = mean(abs(y/x-1) for x,y in pairs[1:])
    (output/'trend.json').write_text(json.dumps(dict(median_ms=hardware,cycles=model,
                normalized_hw_and_sim=pairs,mean_abs_relative_error_excluding_anchor=error),indent=2))
    print('normalized error',error)

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=['one','sweep','trend'])
    p.add_argument('--config',default='configs/study.json')
    p.add_argument('--workload',default='phase')
    p.add_argument('--variant',default='base')
    p.add_argument('--policy',choices=a.POLICIES+('drain',),default='joint')
    p.add_argument('--trace')
    p.add_argument('--log')
    p.add_argument('--output',default='results')
    args = p.parse_args()
    config = json.loads(Path(args.config).read_text())
    out = Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    if args.mode=='one':
        m = a.Machine(**(config['machine']|config['variants'][args.variant]))
        grid = a.read_trace(args.trace) if args.trace else a.workload(
            args.workload,m,config['seeds'][0],**config['geometry'])
        log = [] if args.log else None
        print(json.dumps(a.simulate(grid,m,args.policy,log=log),indent=2))
        if args.log:
            Path(args.log).write_text(json.dumps(log))
    else:
        globals()[args.mode](config,out)
