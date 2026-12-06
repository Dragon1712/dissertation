"""Optional real-weather validation: aligned observed/reanalysis NPZ archives.
No synthetic filling or claims of real-data results. See README for the contract.
"""
from week67_common import *
import argparse


def load_archive(path,level):
    with np.load(path,allow_pickle=False) as d:
        required={'x','y','times','navigable',*FEATURES,'provenance'}
        if not required<=set(d.files):raise ValueError(f'{path}: missing {required-set(d.files)}')
        x,y,t=[np.asarray(d[k],float) for k in ('x','y','times')]
        if any(a.ndim!=1 or len(a)<2 or not np.isfinite(a).all() or np.any(np.diff(a)<=0) for a in (x,y,t)):raise ValueError('invalid coordinate axes')
        if t[0]!=0 or t[-1]<120:raise ValueError('weather requires relative hours 0 through >=120')
        grid=GridMap(x,y,np.asarray(d['navigable'],bool),geographic=True)
        arrays={k:np.asarray(d[k],float) for k in FEATURES};shape=arrays['wind_speed'].shape
        if len(shape)!=4 or shape[0]<2 or shape[1:]!=(len(t),len(y),len(x)) or any(a.shape!=shape for a in arrays.values()):raise ValueError('expected (scenario,time,y,x), >=2 genuine scenarios')
        fields=tuple(WeatherField(x,y,t,**{k:a[i] for k,a in arrays.items()}) for i in range(shape[0]))
        provenance=str(d['provenance'].item())
        if not provenance.strip():raise ValueError('provide real dataset provenance')
    p=build_problem_from_fields(grid,fields,CONSTRAINTS[level]);quality=check_weather_data_feasibility(fields,grid=grid)
    if not quality.feasible:raise ValueError(f'data quality rejected: {quality.issues}')
    return p,fields,provenance


def main():
    a=argparse.ArgumentParser();a.add_argument('--target',required=True);a.add_argument('--sources',nargs='+',required=True);a.add_argument('--level',choices=list(CONSTRAINTS),default='normal');a.add_argument('--seed',type=int,default=9601);a.add_argument('--population',type=int,default=24);a.add_argument('--generations',type=int,default=10);args=a.parse_args()
    n=args.population;budget=n*(args.generations+1)
    if n<6 or args.generations<2: a.error('insufficient evaluation budget')
    target,tf,tp=load_archive(args.target,args.level);sources=[]
    for j,path in enumerate(args.sources):
        sp,sf,prov=load_archive(path,'normal')
        if len(sf)!=len(tf) or not all(np.array_equal(getattr(sf[0],k),getattr(tf[0],k)) for k in ('x','y','times')) or not np.array_equal(sp.evaluator.grid.navigable,target.evaluator.grid.navigable):raise ValueError('real archives must be aligned on same grid, times and scenario count')
        src=source_archive(sp,sf,args.seed+10+j,n,budget)
        src.update(provenance=prov,global_distance=global_distance(sf,tf),decision_distance=decision_distance(sf,tf,src['profiles']));sources.append(src)
    g=min(range(len(sources)),key=lambda i:sources[i]['global_distance']);d=min(range(len(sources)),key=lambda i:sources[i]['decision_distance']);raw=[]
    for strategy,j in [('cold_start',None),('global_distance_transfer',g),('decision_distance_transfer',d),('feasibility_gated_transfer',d),('gated_downstream_transfer',d)]:
        p=DownstreamProblem(target) if strategy=='gated_downstream_transfer' else target
        ledger=Budget(p,budget);cached=[];initial=[];gate={}
        if j is not None:
            if 'gated' in strategy:cached,initial,gate=gated_initial(ledger,sources[j],n)
            else:initial=sources[j]['population']
        r=optimize(p,args.seed,n,budget,initial=initial,pre_evaluated=cached,ledger=ledger);r.update(strategy=strategy,selected_source=j,gate=gate);raw.append(r)
    rows=evaluate_group(raw)
    save_report(f'week7_real_weather_v2_{args.level}_{args.seed}.json',dict(experiment='real_weather_pilot_v2',data_type='user_supplied_real_weather_archive_unverified_provenance',target_provenance=tp,source_provenance=[s['provenance'] for s in sources],arrival_window=CONSTRAINTS[args.level],reference_point=REFERENCE_POINT.tolist(),target_budget=budget,shared_historical_archive_evaluations=sum(s['offline_evaluations'] for s in sources),shared_historical_profile_scenario_voyages=sum(s['offline_profile_scenario_voyages'] for s in sources),runs=rows))

if __name__=='__main__':main()
