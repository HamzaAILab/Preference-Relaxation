import unittest
from dashboard import index, compute


class Dashboard(unittest.TestCase):
    def test_paper(self):
        page = index()
        self.assertNotIn('__PAPER__', page)
        self.assertEqual(page.count('"hard_pct":'), 18)

    def test_engines(self):
        for engine in ('mc', 'lazy', 'exact', 'bp'):
            params = dict(engine=engine, gamma='0.01', weight='0', seed='42', samples='800')
            r = compute(params)
            self.assertEqual(len(r['filtered']), 2)
            self.assertEqual(r['truth']['B(x)'], .5)
            self.assertAlmostEqual(r['p']['B(x)'], .5, delta=.08)
            params['gamma'] = ''
            self.assertEqual(compute(params)['filtered'], {})

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            compute(dict(engine='mc', gamma='', weight='nan', seed='42', samples='10'))


if __name__ == '__main__':
    unittest.main()
