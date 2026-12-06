"""Week 7 v2: distance composition ablation with charged target probes."""
from week67_common import *
import argparse
from run_week7_transfer_strategies import sign_test
VARIANTS=('cold_start','weather_only','weather_plus_objective','weather_plus_risk','weather_plus_feasibility')


def run_target(index,n,generations,scenario_count):
    target,fields,level,variability=make_target(index,scenario_count);budget=n*(generations+1)
    sources=make_sources(target,fields,index,n,budget);raw=[]
    # Every diagnostic method receives a fresh ledger. No uncharged cross-method cache.
    for variant in VARIANTS:
        ledger=Budget(target,budget); cached=[];initial=[];selected=None; scores=[]; diagnostics=[]
        if variant=='weather_only':
            scores=[s['decision_distance'] for s in sources]
            selected=int(np.argmin(scores)); initial=sources[selected]['population']
        elif variant!='cold_start':
            cache=[]
            for s in sources:
                checked,d=diagnose(ledger,s,n);cache.append(checked);diagnostics.append(d)
                weather=s['decision_distance']
                scores.append(weather + (d['objective'] if variant=='weather_plus_objective' else
                    d['risk'] if variant=='weather_plus_risk' else 1.-d['feasible_rate']+d['mean_violation']/CONSTRAINTS[level][1]))
            selected=int(np.argmin(scores));cached=cache[selected]
            excluded={id(i) for i in probes(sources[selected],n)}
            initial=[i for i in sources[selected]['population'] if id(i) not in excluded]
        r=optimize(target,12000+index,n,budget,initial=initial,pre_evaluated=cached,ledger=ledger)
        r.update(target_index=index,strategy=variant,constraint_level=level,arrival_limit=CONSTRAINTS[level][1],
                 temporal_variability=variability,selected_source=selected,scores=scores,diagnostics=diagnostics,
                 shared_historical_archive_evaluations=sum(s['offline_evaluations'] for s in sources),
                 shared_historical_profile_scenario_voyages=sum(s['offline_profile_scenario_voyages'] for s in sources))
        raw.append(r)
    return evaluate_group(raw)


def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--targets',type=int,default=TARGET_COUNT);p.add_argument('--population',type=int,default=24);p.add_argument('--generations',type=int,default=10);p.add_argument('--scenarios',type=int,default=12);a=p.parse_args()
    # 4*6 probes + population fill require >24 evaluations in the diagnostic variants.
    if a.smoke:a.targets,a.population,a.generations,a.scenarios=3,8,4,2
    if a.targets<1 or a.population<6 or a.scenarios<2 or a.population*(a.generations+1)<a.population+3*PROBES: p.error('budget too small for all source probes')
    rows=[]
    for i in range(1,a.targets+1):
        rows.extend(run_target(i,a.population,a.generations,a.scenarios));print('week7 ablation target',i,flush=True)
    report=dict(experiment='week7_distance_ablation_v2',smoke=a.smoke,data_type=DATA_TYPE,arrival_windows=CONSTRAINTS,
        target_count=a.targets,population_size=a.population,generations=a.generations,scenario_count=a.scenarios,
        reference_point=REFERENCE_POINT.tolist(),target_evaluations_per_run=a.population*(a.generations+1),
        summary=summarize_runs(rows),constraint_summary={level:summarize_runs([r for r in rows if r['constraint_level']==level]) for level in CONSTRAINTS},
        paired_vs_cold={s:{k:sign_test([r[k] for r in rows if r['strategy']==s]) for k in ('hypervolume_gain','igd_plus_improvement')} for s in VARIANTS[1:]},runs=rows)
    save_report('week7_decision_distance_ablation_v2'+('_smoke' if a.smoke else '')+'.json',report)

if __name__=='__main__':main()
