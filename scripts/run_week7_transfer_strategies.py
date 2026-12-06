"""Week 7 v2: compare transfer policies under 100/70/50h arrival constraints."""
from week67_common import *
import argparse
from math import comb

STRATEGIES=('cold_start','random_migration','direct_inheritance','global_distance_transfer',
            'decision_distance_transfer','feasibility_gated_transfer','gated_downstream_transfer')


def sign_test(values):
    v=[x for x in values if x is not None and abs(x)>1e-12]; n=len(v)
    if not n: return dict(n=0,p=None,wins=0,losses=0)
    wins=sum(x>0 for x in v);tail=min(wins,n-wins)
    return dict(n=n,p=min(1.,2*sum(comb(n,j) for j in range(tail+1))*.5**n),wins=wins,losses=n-wins)


def run_target(index,n=POPULATION_SIZE,generations=GENERATIONS,scenario_count=12,real=None):
    budget=n*(generations+1)
    if real is None: target,fields,level,variability=make_target(index,scenario_count)
    else: target,fields,level,variability=real
    sources=make_sources(target,fields,index,n,budget)
    global_idx=min(range(len(sources)),key=lambda i:sources[i]['global_distance'])
    decision_idx=min(range(len(sources)),key=lambda i:sources[i]['decision_distance'])
    selections=[None,int(np.random.default_rng(9500+index).integers(0,len(sources))),0,global_idx,decision_idx,decision_idx,decision_idx]
    raw=[]
    for strategy,selected in zip(STRATEGIES,selections):
        problem=DownstreamProblem(target) if strategy=='gated_downstream_transfer' else target
        ledger=Budget(problem,budget); initial=[]; cached=[]; gate={}
        if selected is not None:
            src=sources[selected]
            if strategy.startswith('feasibility_gated') or strategy.startswith('gated_'):
                cached,initial,gate=gated_initial(ledger,src,n)
            else: initial=src['population']
        r=optimize(problem,9600+index,n,budget,initial=initial,pre_evaluated=cached,ledger=ledger)
        r.update(target_index=index,strategy=strategy,constraint_level=level,arrival_limit=CONSTRAINTS[level][1],
                 temporal_variability=variability,selected_source=selected,gate=gate,
                 shared_historical_archive_evaluations=sum(s['offline_evaluations'] for s in sources),
                 shared_historical_profile_scenario_voyages=sum(s['offline_profile_scenario_voyages'] for s in sources))
        raw.append(r)
    raw=evaluate_group(raw)
    # Counterfactual source transfer quality is a separate audit (not used in selection).
    # Charge its full budget separately and do not mix it with online strategy cost.
    audit=[]
    for src in sources:
        r=optimize(target,9600+index,n,budget,initial=src['population'])
        p=feasible_points(r['population']); hv=float(hypervolume(p/REFERENCE_POINT,np.ones(3))) if len(p) else 0.
        audit.append(dict(source_index=src['source_index'],global_distance=src['global_distance'],
            decision_distance=src['decision_distance'],hypervolume=hv,has_feasible=bool(len(p)),
            feasible_rate=float(np.mean([i.feasible for i in r['population']])),audit_evaluations=budget))
    # All-max-speed route enumeration is only a pressure diagnostic, not proof of infeasibility.
    max_speed_trials=[]
    for genes in product(*(range(len(layer)) for layer in target.waypoint_layers)):
        ind=RouteSpeedIndividual(tuple(genes),np.full(target.speed_dimension,target.speed_bounds[1]))
        if target.is_route_valid(ind): max_speed_trials.append(target.evaluate(ind))
    detail=dict(target_index=index,constraint_level=level,arrival_limit=CONSTRAINTS[level][1],
        global_selected=global_idx,decision_selected=decision_idx,selection_disagrees=global_idx!=decision_idx,
        source_audit=audit,source_audit_total_evaluations=sum(r['audit_evaluations'] for r in audit),
        all_max_speed_valid_route_trials=len(max_speed_trials),
        all_max_speed_feasible_route_trials=sum(ind.feasible for ind in max_speed_trials),
        min_violation_at_all_max_speed=min((ind.constraint_violation for ind in max_speed_trials),default=None),
        target_data_quality=check_weather_data_feasibility(fields,grid=target.evaluator.grid).feasible)
    return raw,detail


def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--targets',type=int,default=TARGET_COUNT);p.add_argument('--population',type=int,default=24);p.add_argument('--generations',type=int,default=10);p.add_argument('--scenarios',type=int,default=12);a=p.parse_args()
    if a.smoke: a.targets,a.population,a.generations,a.scenarios=3,8,2,2
    if a.targets<1 or a.population<6 or a.generations<2 or a.scenarios<2: p.error('invalid experimental size')
    rows=[]; details=[]
    for i in range(1,a.targets+1):
        rr,d=run_target(i,a.population,a.generations,a.scenarios);rows.extend(rr);details.append(d);print('week7 target',i,flush=True)
    report=dict(experiment='week7_transfer_strategy_v2',smoke=a.smoke,data_type=DATA_TYPE,
        arrival_windows=CONSTRAINTS,target_count=a.targets,population_size=a.population,generations=a.generations,
        scenario_count=a.scenarios,reference_point=REFERENCE_POINT.tolist(),target_evaluations_per_run=a.population*(a.generations+1),
        summary=summarize_runs(rows),constraint_summary={level:summarize_runs([r for r in rows if r['constraint_level']==level]) for level in CONSTRAINTS},
        paired_vs_cold={s:{k:sign_test([r[k] for r in rows if r['strategy']==s]) for k in ('hypervolume_gain','igd_plus_improvement')} for s in STRATEGIES[1:]},
        source_selection_disagreement_rate=float(np.mean([d['selection_disagrees'] for d in details])),details=details,runs=rows)
    save_report('week7_transfer_strategy_feasibility_v2'+('_smoke' if a.smoke else '')+'.json',report)

if __name__=='__main__':main()
