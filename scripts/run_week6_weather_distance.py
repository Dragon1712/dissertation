"""Week 6 v2: paired distance/transfer relationship and cooperative operator test."""
from week67_common import *
import argparse

# Keep imports used by the original week6/7 unit tests available.
PAIR_SPECS=tuple(dict(pair=i, shift_mode='route' if i%2 else 'off_route',
    amplitude=.4+.15*((i-1)//2), temporal_variability=(.5,1.5,3.,3.)[((i-1)//8)]) for i in range(1,33))


def run_pair(spec,population_size=POPULATION_SIZE,generations=GENERATIONS,scenario_count=12):
    i=spec['pair']; n=population_size; budget=n*(generations+1)
    source,sf=build_problem(7000+(i-1)//2,spec['temporal_variability'],scenario_count)
    tf=apply_weather_shift(sf,spec['shift_mode'],spec['amplitude'])
    target=build_problem_from_fields(source.evaluator.grid,tf)
    archive=source_archive(source,sf,8000+i,n,budget)
    raw=[]
    for name,problem in [('cold_start',target),('direct_inheritance',target),
                         ('local_cooperative',CooperativeRouteSpeedProblem(target)),
                         ('downstream_cooperative',DownstreamProblem(target))]:
        if name=='cold_start': r=optimize(problem,8500+i,n,budget)
        elif name=='direct_inheritance':
            ledger=Budget(problem,budget)
            checked=[ledger.evaluate(ind,'diagnosis_re_evaluation') for ind in archive['population']]
            # No duplicate target re-evaluation: diagnostic outputs seed search directly.
            r=optimize(problem,8500+i,n,budget,pre_evaluated=checked,ledger=ledger)
            initial_rate=float(np.mean([ind.feasible for ind in checked]))
            initial_shift=float(np.mean([np.linalg.norm((np.asarray(b.objectives)-a.objectives)/REFERENCE_POINT) for a,b in zip(archive['population'],checked)]))
        else: r=optimize(problem,8500+i,n,budget,initial=archive['population'])
        r.update(strategy=name,**spec); raw.append(r)
    raw=evaluate_group(raw)
    return dict(**spec,global_distance=global_distance(sf,tf),
        decision_distance=decision_distance(sf,tf,archive['profiles']),
        initial_target_feasible_rate=initial_rate,initial_objective_shift_mean=initial_shift,
        historical_archive_evaluations=budget,historical_profile_scenario_voyages=n,
        source_data_quality=check_weather_data_feasibility(sf,grid=source.evaluator.grid).feasible,
        target_data_quality=check_weather_data_feasibility(tf,grid=target.evaluator.grid).feasible,runs=raw)


def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--pairs',type=int,default=32);p.add_argument('--population',type=int,default=24);p.add_argument('--generations',type=int,default=10);p.add_argument('--scenarios',type=int,default=12);a=p.parse_args()
    if a.smoke: a.pairs,a.population,a.generations,a.scenarios=2,8,2,2
    if not 1<=a.pairs<=32 or a.population<6 or a.generations<1 or a.scenarios<2: p.error('invalid experimental size')
    pairs=[]
    for spec in PAIR_SPECS[:a.pairs]:
        pairs.append(run_pair(spec,a.population,a.generations,a.scenarios));print('week6 pair',spec['pair'],flush=True)
    rows=[r for pair in pairs for r in pair['runs']]
    correlations={}
    for d in ('global_distance','decision_distance'):
        for metric in ('hypervolume_gain','igd_plus_improvement'):
            v=[(pair[d],next(r for r in pair['runs'] if r['strategy']=='direct_inheritance')[metric]) for pair in pairs]
            v=[(x,y) for x,y in v if y is not None]
            correlations[f'{d}_vs_{metric}']=dict(n=len(v),rho=spearman_rank_correlation(*zip(*v)) if len(v)>=2 else None)
    report=dict(experiment='week6_revision_v2',smoke=a.smoke,data_type=DATA_TYPE,population_size=a.population,
        generations=a.generations,scenario_count=a.scenarios,target_budget=a.population*(a.generations+1),
        reference_point=REFERENCE_POINT.tolist(),weather_horizon_hours=120,summary=summarize_runs(rows),
        by_variability={str(v):summarize_runs([r for r in rows if r['temporal_variability']==v]) for v in sorted({r['temporal_variability'] for r in rows})},
        correlations=correlations,pairs=pairs)
    save_report('week6_weather_distance_transfer_v2'+('_smoke' if a.smoke else '')+'.json',report)

if __name__=='__main__': main()
