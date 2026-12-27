"""Run offline with python test_pipeline.py from the project root."""
import unittest,tempfile,math,json,csv
from pathlib import Path
from unittest.mock import patch
from src.dataset import CONFIG,fixture,shape,load,validate,demo,ground
from src.model import infer,choose
from src.train import run,fit,matrix,methods
from src.evaluate import score,report

class Pipeline(unittest.TestCase):
    def test_reference(self):
        for g in CONFIG['thresholds']:
            for engine in ('exact','bp'):
                p,s=infer(load('data/example.json'),engine,g)
                self.assertEqual(list(p.values()),[1,.75,0,.5,.5])
                self.assertEqual(s['filtered'],{'A(x)':1,'C(x)':0})
                self.assertEqual(s['stages'][0]['clauses'],2)
                if engine=='bp':
                    self.assertEqual(max(row[-1] for row in s['trace']),3)

    def test_six_methods(self):
        for _,lazy,g in methods():
            p,s=infer(fixture(),'mc',g,lazy,3000)
            self.assertAlmostEqual(p['B(x)'],.75,delta=.05)
            self.assertEqual(p['A(x)'],1)
            self.assertEqual(p['C(x)'],0)
            if lazy:
                self.assertEqual(s['stages'][0]['cached'],0)
                self.assertEqual(s['stages'][0]['activated'],2)

    def test_threshold(self):
        self.assertEqual(choose({'a':.001,'b':.999,'c':.5},.001),{'a':.001,'b':.999})
        with self.assertRaises(ValueError):
            choose({},.5)
        with patch('src.model.exact',side_effect=[{'A(x)':.999,'C(x)':.001},{'B(x)':.75}]):
            p,_=infer(fixture(),gamma=.001)
            self.assertEqual(p['C(x)'],.001)
            self.assertEqual(p['A(x)'],.999)

    def test_empty_and_conflict(self):
        d=fixture()
        d['queries']=[]
        self.assertEqual(infer(d,gamma=.01)[0],{})
        d['evidence']={'A(x)':False}
        with self.assertRaises(ValueError):
            infer(d,gamma=.01)

    def test_hidden_tree(self):
        d=fixture()
        d['rules']=[[['!A(x)','B(x)'],None]]
        d['queries']=['A(x)']
        for engine in ('exact','bp'):
            self.assertAlmostEqual(infer(d,engine,.01)[0]['A(x)'],1/3)
        d['rules'].append([['B(x)'],-math.log(2)])
        self.assertAlmostEqual(infer(d,'bp')[0]['A(x)'],.25)
        for lazy in (False,True):
            self.assertAlmostEqual(infer(d,'mc',.01,lazy,3000)[0]['A(x)'],.25,delta=.05)

    def test_typed_grounding(self):
        d=fixture()
        d['domains']['item'].append('y')
        self.assertEqual(len(list(ground(d,{},True))),4)
        d['evidence']={'A(x)':False}
        with self.assertRaises(ValueError):
            validate(d)
        d['evidence']={'A(z)':False}
        with self.assertRaises(ValueError):
            validate(d)

    def test_shapes(self):
        for name,c in CONFIG['datasets'].items():
            d=shape(name,c['table'])
            self.assertEqual(len(d['queries']),len(c['queries'])*c['table']**2)
            self.assertEqual(sum(1 for _ in ground(d,{})),len(d['queries']))
        self.assertEqual(len(list(matrix(False)))*len(list(methods())),2040)

    def test_full_query_vectors(self):
        # Force each synthetic query by a hard unit to test vector assembly
        # without exponential enumeration. One sample suffices for these units.
        for name,c in CONFIG['datasets'].items():
            d=shape(name,c['table'])
            for rule in d['rules']:
                rule[1]=None
            p,s=infer(d,'mc',.001,n=1)
            self.assertEqual(list(p),d['queries'])
            self.assertEqual(len(s['filtered']),len(d['queries']))
            self.assertTrue(all(v==1.0 for v in p.values()))

    def test_learning(self):
        train=[demo('Yeast',0,5,i) for i in range(1,4)]
        weights,loss=fit(train,**CONFIG['training'])
        self.assertNotIn(0,weights)
        self.assertLess(loss[-1],loss[0])
        self.assertTrue(set(demo('Yeast',0,5,0)['queries']).isdisjoint(train[0]['labels']))

    def test_scoring(self):
        self.assertEqual(score({'a':1},{'a':False}),(-math.inf,1))
        self.assertAlmostEqual(score({'a':.75},{'a':False})[0],math.log(.25))

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(CONFIG,demo_samples=80), \
             patch('src.train.matrix',return_value=[('Yeast',0,0,5)]):
            root=Path(folder)
            run(None,root)
            paths=list(root.glob('run-*.json'))
            self.assertEqual(len(paths),6)
            for path in paths:
                r=json.loads(path.read_text())
                self.assertEqual(r['status'],'ok')
                self.assertEqual(set(r['labels']),set(r['predictions']))
            before=[p.stat().st_mtime_ns for p in paths]
            run(None,root)
            self.assertEqual(before,[p.stat().st_mtime_ns for p in paths])
            report(root)
            with (root/'table1_comparison.csv').open() as f:
                refs=list(csv.DictReader(f))
                self.assertEqual(len(refs),18)
                self.assertTrue(all(not x['observed_cll'] for x in refs))
            self.assertTrue((root/'figure2_seconds.png').stat().st_size>1000)

if __name__=='__main__':
    unittest.main(verbosity=2)
