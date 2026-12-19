"""Regenerate the report figure from measured data. Optional matplotlib dependency."""
import csv
import json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,
                     'text.color':'#132e47','axes.labelcolor':'#132e47',
                     'axes.titleweight':'bold','svg.hashsalt':'portfolio','svg.fonttype':'none'})
navy,teal,orange = '#264565','#008476','#d66432'
fig, (a,b) = plt.subplots(1,2,figsize=(12.5,4.3),layout='constrained')
for ax in (a,b):
    ax.grid(axis='y',color='#e4ebee')
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)

data = json.loads(Path('results/trend.json').read_text())
for values,label,color in zip(zip(*data['normalized_hw_and_sim']),['RTX 4050','Model'],[teal,navy]):
    a.plot(range(1,9),values,'o-',color=color,label=label)
a.set(title='Gather time relative to stride 1',xlabel='Stride in 32-bit words',ylabel='Normalized duration')
a.legend(frameon=False)
with open('results/holdout.csv') as f:
    rows = list(csv.DictReader(f))
b.axhline(0,color=navy,lw=.8)
for i,(cap,color) in enumerate(zip([16,32,96],[navy,teal,orange])):
    part = [r for r in rows if int(r['mshrs'])==cap]
    y = [float(r['saved_pct']) for r in part]
    b.errorbar([j+(i-1)*.17 for j in range(4)],y,
               yerr=[[max(0,v-float(r['lo'])) for v,r in zip(y,part)],
                     [max(0,float(r['hi'])-v) for v,r in zip(y,part)]],
               fmt='o',capsize=3,color=color,label=f'{cap} entries')
b.set_xticks(range(4),[r['workload'] for r in part])
b.set(title='Partial replay priority versus round robin',ylabel='Simulated cycles saved (%)',xlabel='12 seeds per cell, marginal 95% bootstrap intervals')
b.legend(frameon=False,loc='lower right')

fig.savefig("results/figure.svg",metadata={'Date':None})

# Normalize path whitespace for clean text diffs across plotting backends.
svg = Path("results/figure.svg")
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
