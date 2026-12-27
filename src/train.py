"""Fold-wise weight fitting, deterministic scheduling and atomic run checkpoints."""
import argparse, json, hashlib, platform, time, sys, subprocess
from pathlib import Path
import numpy as np
import psutil
from .dataset import CONFIG, demo, load, ground
from .model import worlds,sat,infer

def fit(train,iterations,ridge,tolerance):
    """Exact conditional log likelihood. Diagonally preconditioned conjugate
    gradients with curvature scaling and backtracking, small complete data only."""
    idx=[i for i,(_,w) in enumerate(train[0]['rules']) if w is not None]
    if not idx:
        return {},[]
    examples=[]
    for d in train:
        if idx!=[i for i,(_,w) in enumerate(d['rules']) if w is not None]:
            raise ValueError('mask mismatch')
        rows=list(ground(d,d['evidence']))
        scope={a for c,_,_ in rows for a,_ in c}
        truth=d['labels']
        if scope-truth.keys() or any(w is None and not sat(c,truth) for c,w,_ in rows):
            raise ValueError('incomplete or infeasible training labels')
        def features(x):
            return np.array([sum(sat(c,x) for c,_,j in rows if i==j) for i in idx])
        examples.append((np.array([features(x) for x in worlds(scope,rows)]),features(truth)))
    def evaluate(w):
        loss=ridge*(w@w)/2
        grad=ridge*w
        h=ridge*np.eye(len(w))
        for X,y in examples:
            z=X@w
            p=np.exp(z-z.max())
            loss+=z.max()+np.log(p.sum())-y@w
            p/=p.sum()
            mu=p@X
            grad+=mu-y
            h+=((X-mu).T*p)@(X-mu)
        return loss,grad,h
    w=np.array([train[0]['rules'][i][1] for i in idx],float)
    history=[]
    for k in range(iterations):
        loss,g,H=evaluate(w)
        history.append(float(loss))
        if np.linalg.norm(g)<tolerance:
            break
        z=g/np.maximum(H.diagonal(),1e-12)
        direction=-z if k%len(w)==0 else -z+max(0,g@(z-old)/den)*direction
        if g@direction>=0:
            direction=-z
        old,den=z,g@z
        scale=-(g@direction)/max(direction@H@direction,1e-30)
        while evaluate(w+scale*direction)[0]>loss+1e-4*scale*(g@direction):
            scale*=.5
            if scale<1e-15:
                raise ArithmeticError('line search failed')
        w+=scale*direction
    return dict(zip(idx,w.tolist())),history

def matrix(synthetic):
    for name,c in CONFIG['datasets'].items():
        for level,hard in enumerate(c['hard']):
            for fold in range(c['folds']):
                for size in ([5,10] if synthetic else range(c['step'],c['max']+1,c['step'])):
                    yield name,level,fold,size

def methods():
    for lazy in (False,True):
        for g in [None,*CONFIG['thresholds']]:
            yield ('Lazy-' if lazy else '')+('MC-SAT' if g is None else f'PR {g}'),lazy,g

def read_fold(root,name,level,f,size):
    if root is None:
        return demo(name,level,size,f)
    d=load(Path(root)/name/str(level)/str(f)/f'{size}.json')
    c=CONFIG['datasets'][name]
    if (len(d['domains'][d['object_type']])!=size or len(d['rules'])!=c['templates']
        or sum(w is None for _,w in d['rules'])!=c['hard'][level]
        or any(a.split('(')[0] not in c['queries'] for a in d['queries'])):
        raise ValueError('manifest mismatch')
    return d

def save(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)

def run(root,out,fresh=False,isolated=False,pretrained=None):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    save(out/'environment.json',dict(config=CONFIG,python=sys.version,os=platform.platform(),
        cpu=platform.processor(),cores=psutil.cpu_count(),ram=psutil.virtual_memory().total))
    fitted={}
    for name,level,f,size in matrix(root is None):
        c=CONFIG['datasets'][name]
        d=read_fold(root,name,level,f,size)
        key=f'{name}-{level}-{f}'
        if key not in fitted:
            train=[read_fold(root,name,level,i,c['max'] if root else 10)
                   for i in range(c['folds']) if i!=f]
            if any(set(d['queries'])&set(t['labels']) for t in train):
                raise ValueError('held-out query in training labels')
            if pretrained:
                source=Path(pretrained)/(key+'.json')
                weights={int(i):float(w) for i,w in json.loads(source.read_text()).items()}
                if set(weights)!={i for i,(_,w) in enumerate(d['rules']) if w is not None} or not all(np.isfinite(list(weights.values()))):
                    raise ValueError('expected finite weights for all and only soft template IDs')
                history=[]
            else:
                weights,history=fit(train,**CONFIG['training'])
            digest=hashlib.sha256(json.dumps(train,sort_keys=True).encode()).hexdigest()
            save(out/f'fit-{key}.json',dict(weights=weights,loss=history,train_sha256=digest))
            fitted[key]=weights,train
        weights,train=fitted[key]
        if any(set(d['queries'])&(t['labels'].keys()|t['evidence'].keys()) for t in train):
            raise ValueError('fold overlap')
        for i,w in weights.items():
            if d['rules'][i][1] is None:
                raise ValueError('hard mask mismatch')
            d['rules'][i][1]=w
        for m,lazy,g in methods():
            path=out/f'run-{key}-{size}-{m.replace(" ","_")}.json'
            budget=CONFIG['samples' if root else 'demo_samples']
            if CONFIG['shared_budget'] and g is not None:
                budget//=2
            seed=CONFIG['seed']+int(hashlib.sha256(key.encode()).hexdigest()[:8],16)
            args=dict(engine='mc',gamma=g,lazy=lazy,n=budget,seed=seed)
            uid=hashlib.sha256(json.dumps([d,args,isolated],sort_keys=True).encode()).hexdigest()
            if path.exists() and not fresh:
                prev=json.loads(path.read_text())
                if prev['id']==uid and prev['status']=='ok':
                    continue
            record=dict(dataset=name,level=level,fold=f,objects=size,method=m,id=uid,
                        origin='supplied' if root else 'synthetic',labels=d['labels'],args=args)
            payload=[{k:v for k,v in d.items() if k!='labels'},args]
            if isolated:
                try:
                    proc=subprocess.run([sys.executable,'-m','src.train','--worker'],
                        input=json.dumps(payload),capture_output=True,text=True,timeout=CONFIG['native']['timeout'])
                    if proc.returncode:
                        raise RuntimeError(f'worker exit {proc.returncode} '+proc.stderr)
                    result=json.loads(proc.stdout)
                except subprocess.TimeoutExpired:
                    result={'status':'timeout'}
            else:
                result=worker(*payload)
            save(path,record|result)
            print(path.name,result['status'],flush=True)

def worker(d,args):
    try:
        probs,stats=infer(d,**args)
        mem=psutil.Process().memory_info()
        peak=getattr(mem,'peak_wset',None)
        if sys.platform!='win32':
            import resource
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
        return dict(status='ok',predictions=probs,stats=stats,peak_mb=(peak or mem.rss)/1e6)
    except (TimeoutError,MemoryError,ValueError) as e:
        return dict(status=type(e).__name__,error=str(e))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data')
    p.add_argument('--pretrained')
    p.add_argument('--out',default='results/demo')
    for flag in ('fresh','isolated','worker','plan'):
        p.add_argument('--'+flag,action='store_true')
    a=p.parse_args()
    if a.worker:
        print(json.dumps(worker(*json.load(sys.stdin))))
    elif a.plan:
        for row in matrix(False):
            for m,_,_ in methods():
                print(*row,m,sep=',')
    else:
        run(a.data,a.out,a.fresh,a.isolated,a.pretrained)
