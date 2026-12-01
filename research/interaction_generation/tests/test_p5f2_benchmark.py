import unittest

from interaction_generation.p5f2_controls import NAMES, recovery_class, select


class P5F2BenchmarkTests(unittest.TestCase):
    def test_recovery_requires_failed_initial_positive_steps_and_frozen_pass(self):
        for initial, steps, final, expected in (
                ('pass',0,'pass','direct'),('fail',1,'pass','recovered'),
                ('fail',0,'pass','other_pass'),('pass',1,'pass','other_pass'),
                ('uncertain',1,'pass','other_pass'),('fail',1,'fail','failed')):
            with self.subTest(initial=initial,steps=steps,final=final):
                self.assertEqual(recovery_class(initial,steps,final),expected)

    def test_selection_prioritizes_guard_and_never_reads_the_batch(self):
        p4 = [dict(exact=True,guards=[True,True,False,True,True])]
        p5 = [dict(raw_base_exact=True, ladder={
            name:dict(outcome='recovered' if i==2 else 'failed',a=False,b=False,score=10-i,steps=i)
            for i,name in enumerate(NAMES)})]
        lock = select(p4,p5)
        self.assertEqual(lock['selected'],NAMES[-1])
        self.assertTrue(all(lock['options'].values()))
