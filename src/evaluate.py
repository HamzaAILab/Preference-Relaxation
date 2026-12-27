"""AAAI 2015 Table 1 metrics, Figure 2 layout and Figure 1 message diagnostics."""
import csv,json,math,statistics,argparse
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .dataset import CONFIG,fixture
from .model import infer
from .train import methods

def score(p,y):
    vals=[p[a] if b else 1-p[a] for a,b in y.items()]
    if not vals:
        return math.nan,0
    return (statistics.mean(map(math.log,vals)) if min(vals)>0 else -math.inf),vals.count(0)

def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def report(path):
    path=Path(path)
    groups=defaultdict(list)
    records=[]
    for file in sorted(path.glob('run-*.json')):
        r=json.loads(file.read_text())
        base={k:r[k] for k in ('origin','dataset','level','objects','method')}
        row=base|dict(fold=r['fold'],status=r['status'])
        if r['status']=='ok':
            p=r['predictions']
            cll,zeros=score(p,r['labels'])
            stats=r['stats']
            ts=stats['phases']
            cons=sum(v for k,v in ts.items() if k!='infer')
            pos=sum(v>.5 for v in stats['filtered'].values())
            row.update(construction_min=cons/60,inference_min=ts['infer']/60,
                seconds=cons+ts['infer'],memory_mb=r['peak_mb'],cll=cll,
                zero_truth=zeros,labeled=len(r['labels']),queries=len(p),
                fixed_true=pos,fixed_false=len(stats['filtered'])-pos)
        groups[tuple(base.items())].append(row)
        records.append(row)
    if not records or len({r['origin'] for r in records})!=1:
        raise ValueError('use one nonempty run directory per source')
    origin=records[0]['origin']
    summary=[]
    for key,rows in groups.items():
        good=[r for r in rows if r['status']=='ok']
        s=dict(key)
        s.update(success=len(good),attempts=len(rows),expected=CONFIG['datasets'][s['dataset']]['folds'])
        for field in ('construction_min','inference_min','seconds','memory_mb','cll'):
            v=[r[field] for r in good if not math.isnan(r[field])]
            s[field]=statistics.mean(v) if v else math.nan
            s[field+'_sd']=statistics.stdev(v) if len(v)>1 and all(map(math.isfinite,v)) else math.nan
        n=sum(r['labeled'] for r in good)
        s['weighted_cll']=sum(r['cll']*r['labeled'] for r in good if r['labeled'])/n if n else math.nan
        summary.append(s)
    write(path/'folds.csv',[{k:r.get(k,'') for k in max(records,key=len)} for r in records])
    write(path/'summary.csv',summary)
    with open('data/table1.csv') as f:
        refs=list(csv.DictReader(f))
    for ref in refs:
        name=ref['dataset']
        level=int(float(ref['hard_pct'][:-1])==max(float(t['hard_pct'][:-1]) for t in refs if t['dataset']==name))
        match=next((s for s in summary if origin=='supplied' and s['dataset']==name and
            s['level']==level and s['objects']==int(ref['objects']) and s['method']==ref['method']),None)
        for k in ('construction_min','inference_min','memory_mb','cll'):
            ref['observed_'+k]=match[k] if match else ''
            ref['delta_'+k]=match[k]-float(ref[k]) if match else ''
        ref['successful_folds']=match['success'] if match else ''
    write(path/'table1_comparison.csv',refs)
    _,stats=infer(fixture(),'bp',.001)
    with (path/'figure1_trace.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['sweep','local_factor','atom','eq1_true','eq2_true','streak'])
        w.writerows(stats['trace'])
    for metric,label in [('seconds','Total time (s)'),('memory_mb','Peak RSS (MB)')]:
        fig,axes=plt.subplots(2,3,figsize=(12,6.5))
        for j,name in enumerate(CONFIG['datasets']):
            for level in (0,1):
                ax=axes[level,j]
                for i,(m,_,_) in enumerate(methods()):
                    pts=sorted((s['objects'],s[metric] if s['success']==s['expected'] else math.nan)
                        for s in summary if (s['dataset'],s['level'],s['method'])==(name,level,m))
                    ax.plot([x for x,y in pts],[y for x,y in pts],marker='o',ms=4,label=m,
                            ls='--' if i>=3 else '-')
                ax.set_title(name+' · '+['lower','higher'][level]+' determinism',fontsize=11)
                if j==0:
                    ax.set_ylabel(label)
                if level:
                    ax.set_xlabel('Objects')
                ax.grid(alpha=.2)
        fig.suptitle(f'{origin.capitalize()} runs  |  {label}  |  Python reference backend',fontsize=15)
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=6,frameon=False)
        fig.tight_layout(rect=(0,.08,1,.97))
        fig.savefig(path/f'figure2_{metric}.png',dpi=150)
        plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('path',nargs='?',default='results/demo')
    report(parser.parse_args().path)
