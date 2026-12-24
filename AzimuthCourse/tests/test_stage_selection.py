import unittest
from experiments.ablation.acceptance import verdict, lineage


class Evaluation(unittest.TestCase):
    def test_missing(self):
        self.assertFalse(verdict(['x'], {}, count=1)['technical'])

    def test_mirror(self):
        r = dict(family='a', pose='x', rgb=['x'], joints_m=[[i,0,0] for i in range(22)])
        q = dict(r, family='b', pose='y', rgb=['y'])
        from experiments.ablation.acceptance import MIRROR
        q['joints_m'] = [[-i,0,0] for i in MIRROR]
        check = lineage({'s':[r]}, [q], {'origin':'test'}, expected={'s':1}, count=1)
        self.assertEqual(check['conflicts']['s/mirror'], 1)
        self.assertFalse(check['clear'])
