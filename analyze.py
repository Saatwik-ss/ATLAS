"""Exact sign-flip tests on matched synthetic traces, Holm across 12 cells."""
import csv
import itertools
from pathlib import Path
import statistics
import random
from study import interval

def main():
    with open('results/followup.csv') as file:
        data = list(csv.DictReader(file))
    rng = random.Random(1234)
    summary = []
    for name,cap in itertools.product(('scatter','phase','barrier','mixed'),('16','32','96')):
        group = [r for r in data if r['workload']==name and r['mshrs']==cap]
        paired = {p:{int(r['seed']):r for r in group if r['policy']==p} for p in ('drain','rr','joint')}
        seeds = list(range(401,413))
        assert all(set(v)==set(seeds) for v in paired.values())
        diff = [float(paired['drain'][s]['saved_pct']) for s in seeds]
        observed = abs(sum(diff))
        total = sum(abs(sum(a*b for a,b in zip(sign,diff)))>=observed-1e-10
                    for sign in itertools.product([-1,1],repeat=len(diff)))
        lo,hi = interval(diff,rng)
        avg = lambda p,k: statistics.mean(float(paired[p][s][k]) for s in seeds)
        summary.append(dict(workload=name,mshrs=cap,saved_pct=statistics.mean(diff),
                            lo=lo,hi=hi,p=total/(2**len(diff)),
                            rr_retries=avg('rr','retries'),drain_retries=avg('drain','retries'),
                            rr_wait=avg('rr','wait'),drain_wait=avg('drain','wait')))
    prior = 0.
    for i,r in enumerate(sorted(summary,key=lambda r:r['p'])):
        prior = max(prior,min(1.,(len(summary)-i)*r['p']))
        r['holm_p'] = prior
    with Path('results/holdout.csv').open('w',newline='') as file:
        w = csv.DictWriter(file,fieldnames=summary[0])
        w.writeheader()
        w.writerows(summary)

if __name__=='__main__':
    main()
