"""Explicit open-world data. Atoms are strings, e.g. R(a,b)."""
import json, math, itertools
from pathlib import Path
import yaml

CONFIG = yaml.safe_load(Path('config.yaml').read_text())

def atom(s):
    name, args = s.removesuffix(')').split('(')
    if not s.endswith(')'):
        raise ValueError(s)
    return name, args.split(',') if args else []

def validate(d):
    def check(s, types=None):
        name, args = atom(s)
        for x,t in zip(args,d['schema'][name],strict=True):
            if types is not None and x.startswith('?'):
                if types.setdefault(x,t)!=t:
                    raise ValueError('variable type conflict')
            elif x not in d['domains'][t]:
                raise ValueError(s)
    q=d['queries']
    if len(set(q))!=len(q) or set(q)&d['evidence'].keys() or d['labels'].keys()-set(q):
        raise ValueError('duplicate, leaked or invalid target')
    for s in q+list(d['evidence']):
        check(s)
    for v in [*d['labels'].values(),*d['evidence'].values()]:
        if type(v)!=bool:
            raise ValueError('expected boolean')
    for vals in d['domains'].values():
        if len(set(vals))!=len(vals):
            raise ValueError('duplicate constant')
    for clause,w in d['rules']:
        if w is not None and not math.isfinite(w):
            raise ValueError('weight')
        types={}
        for lit in clause:
            check(lit.removeprefix('!'),types)
    return d

def load(path):
    def unique(pairs):
        if len(dict(pairs))!=len(pairs):
            raise ValueError('duplicate key')
        return dict(pairs)
    return validate(json.loads(Path(path).read_text(),object_pairs_hook=unique))

def ground(d, fixed, hard=False):
    """Stream substitutions. Skip preferences before computing their domains."""
    for i,(rule,w) in enumerate(d['rules']):
        if hard and w is not None:
            continue
        terms=[]
        variables={}
        for lit in rule:
            name,args=atom(lit.removeprefix('!'))
            terms.append((name,args,not lit.startswith('!')))
            for x,t in zip(args,d['schema'][name]):
                if x.startswith('?'):
                    variables[x]=d['domains'][t]
        for row in itertools.product(*variables.values()):
            sub=dict(zip(variables,row))
            clause={}
            for name,args,b in terms:
                a=name+'('+','.join(sub.get(x,x) for x in args)+')'
                if a in fixed:
                    if fixed[a]==b:
                        break
                elif a in clause and clause[a]!=b:
                    break
                else:
                    clause[a]=b
            else:
                if clause:
                    yield tuple(clause.items()),w,i
                elif w is None:
                    raise ValueError('unsatisfiable hard clause')

def shape(name,n):
    spec=CONFIG['datasets'][name]
    objects=list(map(str,range(n)))
    schema={p:['obj','obj'] for p in spec['queries']}
    q=[f'{p}({a},{b})' for p in schema for a in objects for b in objects]
    return validate(dict(domains={'obj':objects},schema=schema,queries=q,
                         evidence={},labels={},rules=[[[p+'(?x,?y)'],0.2] for p in schema]))

def fixture():
    return validate(dict(domains={'item':['x']},schema={p:['item'] for p in 'ABCDE'},
        queries=[p+'(x)' for p in 'ABCDE'],evidence={},labels={},
        rules=[[['A(?i)'],None],[['!C(?i)'],None],[['B(?i)'],math.log(3)]]))

def demo(name,level,n,fold):
    """Small relational subgraph in a typed domain. Synthetic labels only."""
    keys=CONFIG['datasets'][name]['queries']
    objs=[f'f{fold}_{i}' for i in range(n)]
    a,b,c=objs[:3]
    q=[f'{p}({a},{b})' for p in keys]+[f'{keys[0]}({b},{c})',f'{keys[0]}({c},{a})']
    rules=[[[q[0]],None],[['!'+q[-1]],None if level else -.35],
           [['!'+q[0],q[-2]],.25],[[q[-2]],.15]]
    rules.extend([ [ [x],.2 ] for x in q[1:-2]])
    labels={x:bool((i+fold)%3) for i,x in enumerate(q)}
    labels[q[0]]=True
    labels[q[-1]]=False
    return validate(dict(domains={'obj':objs},schema={p:['obj','obj'] for p in keys},
                         queries=q,evidence={},labels=labels,rules=rules))
