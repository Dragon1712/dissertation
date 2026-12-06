"""Revision v2: budget-accounted week 6/7 experiments (no dependency changes)."""
from __future__ import annotations
import json, time, sys
from pathlib import Path
from collections import Counter
from dataclasses import replace
from itertools import product
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from shipopt import (EnsembleVoyageEvaluator, NSGA2Config, RouteSpeedProblem,
                     VesselModel, make_controlled_ensemble, check_weather_data_feasibility)
from shipopt.environment import WeatherField, GridMap
from shipopt.optimization import (RouteSpeedIndividual, CooperativeRouteSpeedProblem,
    _assign_rank_and_crowding, _tournament, _environmental_selection)
from shipopt.metrics import hypervolume, igd_plus, nondominated_mask
from shipopt.transfer import spearman_rank_correlation

# Same scales for every source and target; fixed before inspecting outcomes.
REFERENCE_POINT = np.array([5000., 120., 7000.])
SCALES = np.array([20., np.pi, 5., 2., np.pi])
FEATURES = ('wind_speed','wind_direction','wave_height','current_speed','current_direction')
CONSTRAINTS = {'normal': (0.,100.), 'tight': (0.,70.), 'extreme': (0.,50.)}
POPULATION_SIZE = 24
GENERATIONS = 10
TARGET_COUNT = 24
SOURCE_COUNT = 4
PROBES = 6
DATA_TYPE = 'controlled_synthetic_weather_ensemble'


def build_problem_from_fields(grid, fields, arrival_window=(0.,100.)):
    return RouteSpeedProblem(EnsembleVoyageEvaluator(grid, fields, VesselModel(),
        cvar_alpha=.90, speed_bounds=(12.,20.)), (120.,27.), (130.,27.),
        (((123.,26.),(123.,27.),(123.,28.)), ((126.,26.),(126.,27.),(126.,28.)),
         ((128.5,26.),(128.5,27.),(128.5,28.))), speed_bounds=(12.,20.),
         arrival_window=arrival_window)


def build_problem(seed, temporal_variability, scenario_count=12, arrival_window=(0.,100.)):
    grid, fields = make_controlled_ensemble(scenario_count=scenario_count,nx=31,ny=21,
        time_count=21,seed=seed,temporal_variability=temporal_variability)
    return build_problem_from_fields(grid, fields, arrival_window), fields


def apply_mixed_weather_shift(fields, route_amplitude, off_route_amplitude, *, phase=0., pulse=0., current_bias=0.):
    if min(route_amplitude,off_route_amplitude)<0: raise ValueError('negative perturbation')
    out=[]
    for f in fields:
        x,y=np.meshgrid(f.x,f.y)
        corridor=((y>=25.5)&(y<=28.5)&(x>=120)&(x<=130)).astype(float)
        off=((y>=29.5)&(y<=35.)).astype(float)
        t=f.times[:,None,None]
        # A moving localized storm; time variation is not truncated at hour 24.
        center=122.+5.*np.sin(t/21.+phase)
        storm=np.exp(-((x[None]-center)/1.4)**2-((y[None]-27.)/1.0)**2)
        amp=(route_amplitude*corridor+off_route_amplitude*off)[None]*(1.+.2*np.sin(t/7.+phase))+pulse*storm
        out.append(WeatherField(x=f.x,y=f.y,times=f.times,
            wind_speed=np.maximum(0.,f.wind_speed+amp),
            wind_direction=f.wind_direction+.025*amp,
            wave_height=np.maximum(0.,f.wave_height+.10*amp),
            current_speed=np.maximum(0.,f.current_speed+.025*amp+current_bias*corridor[None]),
            current_direction=f.current_direction-.018*amp))
    return tuple(out)


def apply_weather_shift(fields,mode,amplitude):
    if mode not in ('route','off_route','global'): raise ValueError(mode)
    return apply_mixed_weather_shift(fields, amplitude if mode!='off_route' else 0., amplitude if mode!='route' else 0.)


def _diff(a,b,k):
    d=np.asarray(a)-np.asarray(b)
    if k in (1,4): d=(d+np.pi)%(2*np.pi)-np.pi
    return d/SCALES[k]


def global_distance(source,target):
    return float(np.sqrt(np.mean([np.mean(_diff(getattr(a,k),getattr(b,k),i)**2)
        for a,b in zip(source,target,strict=True) for i,k in enumerate(FEATURES)])))


def route_time_profile(problem, individual):
    # Historical single-scenario voyage only. Cache offline and report this cost.
    route=problem.build_route(individual)
    v=problem.evaluator._evaluators[0].evaluate_voyage(route,individual.speeds,0.,
        problem.arrival_window,validate_route=False)
    times=[0.]+[leg.arrival_time for leg in v.legs]
    weights=[leg.distance for leg in v.legs]
    # Weather is actually sampled at departure of each leg by the evaluator.
    return route[:-1],times[:-1],weights


def decision_distance(source,target,profiles):
    errors=[]
    for route,times,weights in profiles:
        w=np.asarray(weights)/np.sum(weights)
        for a,b in zip(source,target,strict=True):
            err=0.
            for (x,y),t,weight in zip(route,times,w):
                u,v=a.sample(x,y,t),b.sample(x,y,t)
                err+=weight*sum(float(_diff(getattr(u,k),getattr(v,k),i))**2 for i,k in enumerate(FEATURES))/len(FEATURES)
            errors.append(err)
    return float(np.sqrt(np.mean(errors)))


def feasible_points(pop):
    p=np.asarray([i.objectives for i in pop if i.feasible and i.objectives is not None],dtype=float).reshape(-1,3)
    if not np.isfinite(p).all(): raise ValueError('nonfinite feasible objectives')
    return np.unique(p[nondominated_mask(p)],axis=0) if len(p) else p


def common_front(results):
    p=np.vstack([feasible_points(r['population']) for r in results])
    return np.unique(p[nondominated_mask(p)],axis=0) if len(p) else p


def metrics(pop,reference):
    p=feasible_points(pop)
    if len(p) and np.any(p>REFERENCE_POINT):
        raise ValueError('fixed HV reference does not dominate feasible points; revise protocol globally')
    return dict(has_feasible=bool(len(p)), feasible_count=sum(bool(i.feasible) for i in pop),
        feasible_rate=float(np.mean([i.feasible for i in pop])),front_size=len(p),
        hypervolume=float(hypervolume(p/REFERENCE_POINT,np.ones(3))) if len(p) else 0.,
        igd_plus=float(igd_plus(p/REFERENCE_POINT,reference/REFERENCE_POINT)) if len(p) and len(reference) else None,
        min_constraint_violation=float(min(i.constraint_violation for i in pop)))


class Budget:
    def __init__(self,problem,total):
        self.problem=problem; self.total=total; self.counts=Counter()
    @property
    def used(self): return sum(self.counts.values())
    @property
    def remaining(self): return self.total-self.used
    def evaluate(self,individual,category):
        if self.remaining<=0: raise RuntimeError('evaluation budget exhausted')
        self.counts[category]+=1
        return self.problem.evaluate(individual.clone())


class DownstreamProblem(CooperativeRouteSpeedProblem):
    """Propagate a changed route/speed's arrival offsets to later legs.

    Predictor uses a historical representative scenario and current projection only;
    it never evaluates a complete objective or calls the ensemble evaluator.
    Auxiliary weather queries are separately counted, not hidden as objective calls.
    """
    def __init__(self,base):
        super().__init__(base); self.predictor_samples=0
    def _current(self,a,b,t):
        f=self.evaluator.weather_fields[0]; state=f.sample(*a,float(t)); self.predictor_samples+=1
        heading=np.arctan2(b[1]-a[1],b[0]-a[0])
        return .25*3.6*state.current_speed*np.cos(state.current_direction-heading)
    def _profile(self,ind):
        route=self.build_route(ind); t=0.; times=[]
        for a,b,s in zip(route[:-1],route[1:],ind.speeds):
            d=self.evaluator.grid.distance(a,b)
            t+=d/max(.1,1.852*s+self._current(a,b,t)); times.append(t)
        return times
    def mutate(self,individual,rng,probability,speed_mutation_std=.8):
        candidate=super().mutate(individual,rng,probability,speed_mutation_std)
        changed=[j for j,(a,b) in enumerate(zip(individual.route_genes,candidate.route_genes)) if a!=b]
        changed += [j for j,(a,b) in enumerate(zip(individual.speeds,candidate.speeds)) if abs(a-b)>1e-9]
        if not changed: return candidate
        old=self._profile(individual); route=self.build_route(candidate); speeds=candidate.speeds.copy(); t=0.
        first=min(changed)
        for j,(a,b) in enumerate(zip(route[:-1],route[1:])):
            d=self.evaluator.grid.distance(a,b); c=self._current(a,b,t)
            if j>first:
                desired=old[j]-t
                if desired>0:
                    correction=(d/desired-c)/1.852
                else:
                    correction=self.speed_bounds[1]
                # Partial rather than exact synchronization preserves speed exploration.
                speeds[j]=np.clip(.65*speeds[j]+.35*correction,*self.speed_bounds)
            t+=d/max(.1,1.852*speeds[j]+c)
        return self.repair(RouteSpeedIndividual(candidate.route_genes,speeds))


def optimize(problem,seed,population_size,budget,initial=(),pre_evaluated=(),ledger=None):
    """Fixed objective-evaluation budget, including discarded diagnosis and repairs.
    Pre-evaluated items may only originate from this target ledger.
    """
    start=time.perf_counter(); rng=np.random.default_rng(seed)
    ledger=ledger or Budget(problem,budget)
    if ledger.problem is not problem or ledger.total!=budget: raise ValueError('ledger mismatch')
    pop=list(pre_evaluated)[:population_size]
    if len(pop)>ledger.used: raise ValueError('unaccounted cached individuals')
    for ind in initial:
        if len(pop)>=population_size: break
        pop.append(ledger.evaluate(ind,'initial_re_evaluation'))
    while len(pop)<population_size:
        pop.append(ledger.evaluate(problem.random_individual(rng),'random_initialization'))
    history=[]
    def record():
        p=feasible_points(pop)
        history.append(dict(evaluations=ledger.used,feasible_count=sum(i.feasible for i in pop),
            hypervolume=float(hypervolume(p/REFERENCE_POINT,np.ones(3))) if len(p) else 0.))
    record()
    while ledger.remaining:
        _assign_rank_and_crowding(pop); children=[]
        while len(children)<population_size and ledger.remaining:
            a,b=_tournament(pop,rng),_tournament(pop,rng)
            pair=problem.crossover(a,b,rng) if rng.random()<.9 else (a.clone(),b.clone())
            for item in pair:
                if len(children)>=population_size or not ledger.remaining: break
                child=problem.mutate(item,rng,1./(len(problem.waypoint_layers)+problem.speed_dimension),.8)
                children.append(ledger.evaluate(child,'offspring'))
        pop=_environmental_selection(pop+children,population_size); record()
    assert ledger.used==budget
    return dict(population=pop,history=history,evaluation_count=ledger.used,
        evaluation_breakdown=dict(ledger.counts),scenario_voyage_evaluations=ledger.used*len(problem.evaluator.weather_fields),
        predictor_weather_samples=getattr(problem,'predictor_samples',0),search_seconds=time.perf_counter()-start)


def source_archive(problem,fields,seed,n,budget):
    r=optimize(problem,seed,n,budget)
    pop=r['population']
    # Deterministic spread of probes via Pareto rank/crowding, then random-free stride.
    _assign_rank_and_crowding(pop)
    pop=sorted(pop,key=lambda i:(i.rank,-i.crowding_distance))
    return dict(population=pop,fields=fields,profiles=[route_time_profile(problem,i) for i in pop],
        offline_evaluations=budget,offline_profile_scenario_voyages=len(pop))


def make_target(index,scenario_count=12):
    level=list(CONSTRAINTS)[(index-1)%3]
    variability=(.5,1.5,3.)[((index-1)//3)%3]
    p,f=build_problem(9000+index,variability,scenario_count,CONSTRAINTS[level])
    f=apply_mixed_weather_shift(f,.3,.3,phase=index*.4,pulse=1.5 if variability>=1.5 else .3)
    return build_problem_from_fields(p.evaluator.grid,f,CONSTRAINTS[level]),f,level,variability


def make_sources(target,fields,index,n,budget):
    # Orthogonal perturbations create a global-vs-corridor ranking crossover.
    # Source 0: globally close but disturbed corridor; source 1: globally far, route close.
    # Source 2: moving storm; source 3: broad regime shift including current.
    specs=[(1.6,.05,0.,0.,0.),(.05,6.,0.,0.,0.),(.35,.35,2.,4.,0.),(2.4,3.,1.,2.,.3)]
    result=[]
    for j,(route,off,phase,pulse,current) in enumerate(specs):
        sf=apply_mixed_weather_shift(fields,route,off,phase=phase+index*.13,pulse=pulse,current_bias=current)
        # Historical schedules may differ; source feasibility is not target feasibility.
        sp=build_problem_from_fields(target.evaluator.grid,sf,(0.,100.))
        arc=source_archive(sp,sf,9100+index*10+j,n,budget)
        arc.update(source_index=j,global_distance=global_distance(sf,fields),
            decision_distance=decision_distance(sf,fields,arc['profiles']),source_spec=list(specs[j]))
        result.append(arc)
    return result


def probes(source,n):
    pop=source['population']; idx=np.linspace(0,len(pop)-1,min(PROBES,n),dtype=int)
    return [pop[i] for i in idx]


def diagnose(ledger,source,n):
    old=probes(source,n); new=[ledger.evaluate(i,'diagnosis') for i in old]
    delta=np.asarray([(np.asarray(b.objectives)-a.objectives)/REFERENCE_POINT for a,b in zip(old,new)])
    return new,dict(feasible_rate=float(np.mean([i.feasible for i in new])),
        mean_violation=float(np.mean([i.constraint_violation for i in new])),
        objective=float(np.mean(np.linalg.norm(delta,axis=1))),risk=float(np.mean(abs(delta[:,2]))))


def gated_initial(ledger,source,n):
    checked,diag=diagnose(ledger,source,n)
    # Predeclared gate; no tuning against the test outcomes.
    if diag['feasible_rate']>=.5:
        excluded={id(i) for i in probes(source,n)}
        return checked,[i for i in source['population'] if id(i) not in excluded],dict(diag,gate='transfer')
    repaired=[]
    for ind in checked:
        if ind.feasible: repaired.append(ind); continue
        speeds=np.minimum(ledger.problem.speed_bounds[1],ind.speeds*1.15)
        repaired.append(ledger.evaluate(RouteSpeedIndividual(ind.route_genes,speeds),'repair_re_evaluation'))
    rate=float(np.mean([i.feasible for i in repaired]))
    if rate>=.5:
        return [i for i in repaired if i.feasible],[],dict(diag,gate='repair_then_mix',repair_feasible_rate=rate)
    return [],[],dict(diag,gate='restart',repair_feasible_rate=rate)


def evaluate_group(raw):
    reference=common_front(raw)
    for r in raw:
        r.update(metrics(r['population'],reference))
        r['first_feasible_evaluations']=next((h['evaluations'] for h in r['history'] if h['feasible_count']>0),None)
        del r['population']
    cold=next(r for r in raw if r['strategy']=='cold_start')
    for r in raw:
        both=r['has_feasible'] and cold['has_feasible']
        r['hypervolume_gain']=r['hypervolume']-cold['hypervolume']
        r['igd_plus_improvement']=cold['igd_plus']-r['igd_plus'] if both else None
        r['negative_migration']=bool((cold['has_feasible'] and not r['has_feasible']) or
            (both and (r['hypervolume_gain']<-1e-12 or r['igd_plus_improvement']<-1e-12))) if (r['has_feasible'] or cold['has_feasible']) else None
        r['recovery_evaluations']=next((h['evaluations'] for h in r['history'] if h['feasible_count'] and h['hypervolume']>=cold['hypervolume']-1e-12),None) if cold['has_feasible'] else None
    return raw


def summary(values):
    a=np.asarray([v for v in values if v is not None],float)
    if not len(a): return dict(n=0,mean=None,median=None,std=None,ci95_low=None,ci95_high=None)
    sd=float(a.std(ddof=1)) if len(a)>1 else 0.; m=float(a.mean()); margin=1.96*sd/np.sqrt(len(a))
    return dict(n=len(a),mean=m,median=float(np.median(a)),std=sd,ci95_low=m-margin,ci95_high=m+margin)


def summarize_runs(rows):
    out={}
    for strategy in sorted({r['strategy'] for r in rows}):
        rr=[r for r in rows if r['strategy']==strategy]
        out[strategy]=dict(runs=len(rr),no_feasible_runs=sum(not r['has_feasible'] for r in rr),
            negative_migration=summary([r['negative_migration'] for r in rr]),
            **{k:summary([r[k] for r in rr]) for k in ('hypervolume','igd_plus','feasible_rate','hypervolume_gain','igd_plus_improvement','evaluation_count','recovery_evaluations','first_feasible_evaluations','min_constraint_violation')})
    return out


def save_report(name,report):
    path=ROOT/'results'/name; path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(path)
