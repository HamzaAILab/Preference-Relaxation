"""Preference Relaxation, Ibrahim, Pal & Pesant (AAAI 2015), pp. 1757–59."""
from itertools import product
import math, random, time
from .dataset import ground, CONFIG
from .backends.sat import sat,sample

def worlds(scope,rows):
    if len(scope)>18:
        raise ValueError('enumeration limited to 18 variables')
    names=sorted(scope)
    for bits in product((False,True),repeat=len(names)):
        x=dict(zip(names,bits))
        if all(sat(c,x) for c,w,_ in rows if w is None):
            yield x

def exact(scope,rows):
    pairs=[(x,sum(w for c,w,_ in rows if w is not None and sat(c,x)))
           for x in worlds(scope,rows)]
    if not pairs:
        raise ValueError('unsatisfiable')
    top=max(v for _,v in pairs)
    mass=[(x,math.exp(v-top)) for x,v in pairs]
    z=sum(v for _,v in mass)
    return {a:sum(v for x,v in mass if x[a])/z for a in scope}

def norm(v):
    z=sum(v)
    if not z:
        raise ValueError('zero BP mass')
    return tuple(x/z for x in v)

def bp(rows,scope,eligible,gamma,trace,repeat,tolerance,cap):
    """Eq. (1) cavity products and Eq. (2) factor sums. Internal order F,T."""
    edges={(i,a):(.5,.5) for i,(c,_,_) in enumerate(rows) for a,_ in c}
    neighbors={a:[] for a in scope}
    for i,a in edges:
        neighbors[a].append(i)
    streak={}
    def cavity(a,skip=None):
        return norm([math.prod(edges[j,a][b] for j in neighbors[a] if j!=skip)
                     for b in (0,1)])
    for step in range(cap):
        incoming={(i,a):cavity(a,i) for i,a in edges}
        new={}
        fixes={}
        for (i,a),old in edges.items():
            c,w,_=rows[i]
            # Disjunction is false only if every other literal is false.
            fail=math.prod(incoming[i,k][not b] for k,b in c if k!=a)
            pos=dict(c)[a]
            yes,no=(1.,0.) if w is None else (math.exp(min(w,0)),math.exp(min(-w,0)))
            msg=new[i,a]=norm([yes if b==pos else (1-fail)*yes+fail*no for b in (0,1)])
            p=msg[1]
            if a in eligible and (p<gamma or p>1-gamma):
                count=1+(streak.get((i,a),0) if abs(p-old[1])<=1e-12 else 0)
                streak[i,a]=count
                if count>=repeat:
                    if a in fixes and (fixes[a]>.5)!=(p>.5):
                        raise ValueError('conflicting BP fixes')
                    fixes[a]=p
            else:
                streak[i,a]=0
            trace.append([step,i,a,incoming[i,a][1],p,streak[i,a]])
        delta=max((abs(new[k][1]-v[1]) for k,v in edges.items()),default=0)
        edges=new
        if fixes or (delta<tolerance and not any(streak.values())):
            return {a:cavity(a)[1] for a in scope},fixes
    raise TimeoutError('BP cap')

def choose(probs,g):
    if not 0<=g<.5:
        raise ValueError('gamma')
    return {a:p for a,p in probs.items() if p<=g or p>=1-g}

def infer(d,engine='exact',gamma=None,lazy=False,n=10000,seed=42):
    """Algorithm 1. Stage-one estimates and Boolean conditioning stay separate."""
    if n<1 or engine not in ('exact','bp','mc'):
        raise ValueError('invalid engine or budget')
    q=d['queries']
    fixed=d['evidence'].copy()
    kept={}
    stats={'phases':{},'trace':[],'stages':[]}
    def stage(hard):
        start=time.perf_counter()
        def generate():
            return ground(d,fixed,hard)
        cache=None if lazy and engine=='mc' else list(generate())
        stream=generate if cache is None else lambda:iter(cache)
        scope=set()
        count=0
        for c,_,_ in stream():
            scope.update(a for a,_ in c)
            count+=1
        ready=time.perf_counter()
        eligible=(scope&set(q))-kept.keys() if hard else set()
        fixes={}
        peak=activated=0
        if engine=='exact':
            probs=exact(scope,cache)
        elif engine=='bp':
            probs,fixes=bp(cache,scope,eligible,gamma,stats['trace'],**CONFIG['bp'])
        else:
            probs,peak,activated=sample(stream,scope,n,random.Random(seed+int(not hard)),lazy)
        end=time.perf_counter()
        for key,v in [('hard_build' if hard else 'build',ready-start),
                      ('hard_infer' if hard else 'infer',end-ready)]:
            stats['phases'][key]=stats['phases'].get(key,0)+v
        stats['stages'].append(dict(hard=hard,atoms=len(scope),clauses=count,
            activated=activated,cached=0 if cache is None else count,peak_selected=peak,
            samples=n if engine=='mc' else 0,seed=seed+int(not hard)))
        return probs,eligible,fixes
    if gamma is not None:
        choose({},gamma)
        while True:
            probs,eligible,fixes=stage(True)
            start=time.perf_counter()
            if engine!='bp':
                fixes=choose({a:probs[a] for a in eligible},gamma)
            kept.update(fixes)
            fixed.update({a:p>.5 for a,p in fixes.items()})
            stats['phases']['filter']=stats['phases'].get('filter',0)+time.perf_counter()-start
            if engine!='bp' or not fixes:
                break
    final,_,_=stage(False)
    stats['filtered']=kept
    return {a:kept.get(a,final.get(a,.5)) for a in q},stats
