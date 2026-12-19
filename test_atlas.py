import unittest
from atlas import *

class TestAtlas(unittest.TestCase):
    def test_combine(self):
        self.assertEqual(sectors(range(0,128,4),32),(0,1,2,3))
        self.assertEqual(sectors([0]*32,32),(0,))
    def test_latency(self):
        op = Op('ld',0,(),(0,))
        self.assertEqual(simulate([[[op,Op('alu',1,(0,))]]])['cycles'],244)
        self.assertEqual(simulate([[[op,Op('alu',1)]]])['cycles'],240)
        self.assertEqual(simulate([[[op,op]]])['cycles'],252)
    def test_merge(self):
        op = Op('ld',0,(),(0,))
        r = simulate([[[op],[op]],[[op],[op]]])
        self.assertEqual((r['dram'],r['l2_merged'],r['merged']),(1,1,2))
    def test_resource(self):
        self.assertEqual(Machine().occupancy(4,64,1),4)
        with self.assertRaises(ValueError):
            Machine().occupancy(100,64,0)
    def test_partial(self):
        ld = Op('ld',1,(),(0,32,64,96))
        r = simulate([[[ld]]],Machine(mshrs=1))
        self.assertEqual((r['cycles'],r['peak_mshr'],r['dram']),(960,1,4))
    def test_reconverge(self):
        bar = Op('bar')
        self.assertEqual(simulate([[[bar],[Op('alu',0),bar]]])['cycles'],5)
        with self.assertRaises(ValueError):
            simulate([[[bar],[Op('alu',0)]]])
    def test_cache(self):
        c = Cache(1,2)
        c.fill(1); c.fill(2); c.hit(1); c.fill(3)
        self.assertFalse(c.hit(2))
    def test_fairness(self):
        for p in POLICIES+('drain',):
            m = Machine(mshrs=3,sms=3,max_warps=4)
            grid = workload('phase',m,7,7,4,4)
            log = []
            r = simulate(grid,m,p,log=log)
            self.assertEqual(r['instructions'],sum(len(w) for g in grid for w in g))
            self.assertEqual(r['cycles'],simulate(grid,m,p)['cycles'])
            self.assertTrue(all(t<r['cycles'] for t,*_ in log))

    def test_recorded_followup(self):
        import csv
        with open('results/followup.csv') as f:
            row = next(r for r in csv.DictReader(f) if r['workload']=='barrier'
                       and r['mshrs']=='96' and r['policy']=='drain')
        m = Machine(mshrs=96)
        stats = simulate(workload('barrier',m,int(row['seed']),rounds=9),m,'drain')
        self.assertEqual(int(row['cycles']),stats['cycles'])
        self.assertEqual(int(row['wait']),stats['barrier_wait'])
