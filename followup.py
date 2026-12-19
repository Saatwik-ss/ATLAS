"""Post-study test. New traces, fixed replay preference, no fitted thresholds."""
import csv
import random
import statistics
from pathlib import Path
from atlas import Machine,simulate,workload
from study import interval

def main():
    rows = []
    rng = random.Random(1234)
    for name in ('scatter','phase','barrier','mixed'):
        for cap in (16,32,96):
            m = Machine(mshrs=cap)
            saved = []
            for seed in range(401,413):
                grid = workload(name,m,seed,rounds=9)
                base = simulate(grid,m,'rr')
                for p in ['rr','joint','drain']:
                    r = base if p=='rr' else simulate(grid,m,p)
                    for key in ('instructions','requested_bytes','sectors'):
                        assert r[key]==base[key]
                    pct = 100*(1-r['cycles']/base['cycles'])
                    rows.append(dict(workload=name,mshrs=cap,seed=seed,policy=p,cycles=r['cycles'],
                                     retries=r.get('mshr_retries',0),mean_cta=r['mean_cta_ticks'],
                                     wait=r.get('barrier_wait',0),saved_pct=pct))
                    if p=='drain':
                        saved.append(pct)
            print(name,cap,statistics.mean(saved),interval(saved,rng),flush=True)
    Path('results').mkdir(exist_ok=True)
    with open('results/followup.csv','w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    main()
