"""MC-SAT with a bounded exact uniform SAT transition for small instances."""
import math
from collections import Counter

def sat(c,x):
    return any(x[a]==b for a,b in c)

def uniform(scope, constraints, rng, limit=20000):
    # Propagation leaves every satisfying completion equally likely under rejection.
    fixed={}
    while True:
        before=len(fixed)
        for c in constraints():
            if any(fixed.get(a)==b for a,b in c):
                continue
            left=[(a,b) for a,b in c if a not in fixed]
            if not left:
                raise ValueError('contradiction')
            if len(left)==1:
                a,b=left[0]
                fixed[a]=b
        if len(fixed)==before:
            break
    free=sorted(scope-fixed.keys())
    for _ in range(limit):
        x=fixed|{a:bool(rng.getrandbits(1)) for a in free}
        if all(sat(c,x) for c in constraints()):
            return x
    raise TimeoutError('SAT rejection limit, satisfiability unresolved')

def sample(stream,scope,n,rng,lazy=False):
    """Algorithm 2. Revisit hard clauses on demand on every candidate."""
    active={}
    def hard():
        return (c for c,w,_ in stream() if w is None)
    def mandatory():
        return iter(active) if lazy else hard()
    def draw(constraints):
        while True:
            candidate=uniform(scope,constraints,rng)
            if not lazy:
                return candidate
            violated=next((c for c in hard() if not sat(c,candidate)),None)
            if violated is None:
                return candidate
            active[violated]=True
    x=draw(mandatory)
    counts=Counter()
    peak=0
    for _ in range(n):
        selected=[]
        for c,w,_ in stream():
            if w is None or sat(c,x)!=(w>0):
                continue
            if rng.random() < -math.expm1(-abs(w)):
                if w>0:
                    selected.append(c)
                else:
                    # Reward falsification of the entire disjunction as one event.
                    selected.extend(((a,not b),) for a,b in c)
        def constraints():
            yield from mandatory()
            yield from selected
        peak=max(peak,len(selected))
        x=draw(constraints)
        if not all(sat(c,x) for c in mandatory()):
            raise RuntimeError('invalid retained state')
        counts.update(a for a in x if x[a])
    return {a:counts[a]/n for a in scope},peak,len(active)
