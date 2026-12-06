"""Regression checks for revision v2. Run with the original repository on PYTHONPATH."""
import sys, unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from week67_common import *

class RevisionTests(unittest.TestCase):
    def test_infeasible_never_enters_reference(self):
        a=SimpleNamespace(feasible=False,objectives=(1.,1.,1.),constraint_violation=1.)
        b=SimpleNamespace(feasible=True,objectives=(100.,40.,800.),constraint_violation=0.)
        self.assertEqual(feasible_points([a]).shape,(0,3))
        np.testing.assert_array_equal(common_front([{'population':[a,b]}]),[b.objectives])
        m=metrics([a],np.array([b.objectives]));self.assertFalse(m['has_feasible']);self.assertEqual(m['hypervolume'],0.);self.assertIsNone(m['igd_plus'])
        self.assertEqual(common_front([{'population':[a]}]).shape,(0,3))
    def test_fixed_budget_and_reused_diagnosis(self):
        p,_=build_problem(15,.5,2);n=6;total=18
        ledger=Budget(p,total);rng=np.random.default_rng(9)
        cached=[ledger.evaluate(p.random_individual(rng),'diagnosis') for _ in range(3)]
        r=optimize(p,4,n,total,pre_evaluated=cached,ledger=ledger)
        self.assertEqual(r['evaluation_count'],total)
        self.assertEqual(sum(r['evaluation_breakdown'].values()),total)
        self.assertEqual(r['evaluation_breakdown']['diagnosis'],3)
        self.assertEqual(r['evaluation_breakdown']['random_initialization'],3)
        self.assertEqual(r['scenario_voyage_evaluations'],36)
        with self.assertRaises(RuntimeError):ledger.evaluate(cached[0],'extra')
    def test_weather_coverage_and_constraints(self):
        for i,limit in enumerate((100.,70.,50.),1):
            p,f,level,_=make_target(i,2)
            self.assertEqual(p.arrival_window,(0.,limit));self.assertGreaterEqual(f[0].times[-1],120.)
    def test_distances_disagree_on_controlled_sources(self):
        p,f=build_problem(22,1.5,2)
        a=apply_mixed_weather_shift(f,1.6,.05);b=apply_mixed_weather_shift(f,.05,6.)
        profile=([(120.,27.),(123.,27.),(126.,27.)],[0.,12.,26.],[1.,1.,1.])
        self.assertLess(global_distance(a,f),global_distance(b,f))
        self.assertGreater(decision_distance(a,f,[profile]),decision_distance(b,f,[profile]))
    def test_downstream_mutation_respects_bounds(self):
        p,_=build_problem(19,3.,2);p=DownstreamProblem(p);rng=np.random.default_rng(13)
        i=p.random_individual(rng)
        for _ in range(5):
            i=p.mutate(i,rng,1.,.8);self.assertTrue(p.is_route_valid(i));self.assertTrue(np.all(i.speeds>=12));self.assertTrue(np.all(i.speeds<=20))
        self.assertGreater(p.predictor_samples,0)
    def test_gate_repair_accounting(self):
        p,f=build_problem(22,.5,2,arrival_window=(0.,1.));n=6;total=24
        rng=np.random.default_rng(4);old=[p.evaluate(p.random_individual(rng)) for _ in range(n)]
        ledger=Budget(p,total);cached,initial,d=gated_initial(ledger,{'population':old},n)
        self.assertEqual(d['gate'],'restart');self.assertEqual(ledger.counts['diagnosis'],6);self.assertEqual(ledger.counts['repair_re_evaluation'],6)
        r=optimize(p,5,n,total,initial=initial,pre_evaluated=cached,ledger=ledger)
        self.assertEqual(r['evaluation_count'],total);self.assertFalse(metrics(r['population'],np.empty((0,3)))['has_feasible'])

if __name__=='__main__': unittest.main()
