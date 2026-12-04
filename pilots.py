"""Exploratory simulation with a known synthetic data-generating process."""
import argparse, itertools, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, scipy


def hill(x): return x/(1+x)

def alloc(b,lo=.5,hi=1.5):
    b=np.maximum(np.asarray(b),0); n=len(b)
    if not b.any(): return np.ones(n)
    l=1e-12; h=max(b.max(),1)*10
    for _ in range(60):
        m=(l+h)/2; x=np.clip(np.sqrt(b/m)-1,lo,hi)
        if x.sum()>n: l=m
        else: h=m
    x=np.clip(np.sqrt(b/h)-1,lo,hi)
    deficit=n-x.sum()
    if deficit>1e-8:
        for j in np.argsort(b):
            extra=min(deficit,hi-x[j]); x[j]+=extra; deficit-=extra
            if deficit<1e-8: break
    assert abs(x.sum()-n)<1e-6
    return x

def regret(b,decision):
    optimum=np.sum(b*hill(alloc(b))); return 100*(optimum-np.sum(b*hill(decision)))/max(optimum,1e-12)

def optimizer(r,n,noise,hetero):
    b=2*np.exp(r.normal(0,hetero,n)-hetero**2/2); raw=b+r.normal(0,noise,n); mu=raw.mean(); # empirical normal shrinkage (variance known in this benchmark)
    v=max(np.var(raw,ddof=1)-noise**2,0); shr=mu+v/(v+noise**2)*(raw-mu); out={}
    for m,bh,decision in [('equal',np.full(n,mu),np.ones(n)),('plugin',raw,alloc(raw)),('shrinkage',shr,alloc(shr)),('oracle',b,alloc(b))]:
        gain=np.sum(b*(hill(decision)-hill(np.ones(n)))); pred=np.sum(bh*(hill(decision)-hill(np.ones(n)))); out[m]={'regret_pct':regret(b,decision),'gain_optimism_per_unit':float((pred-gain)/n),'true_gain_per_unit':float(gain/n)}
    return out

SPECS={
'optimizer':(optimizer,{'n':[5,30,100],'noise':[.2,1.0],'hetero':[0,.4]})
}

def run(name,reps,seed,out):
    fn,spec=SPECS[name]; rows=[]
    for i,vals in enumerate(itertools.product(*spec.values())):
        params=dict(zip(spec,vals))
        for rep in range(reps):
            rng=np.random.default_rng(np.random.SeedSequence([seed,i,rep])); result=fn(rng,**params)
            for method,metrics in result.items():
                assert np.isfinite(list(metrics.values())).all(),(name,params,method,metrics)
                rows.append(dict(pilot=name,scenario=i,rep=rep,method=method,**params,**metrics))
    df=pd.DataFrame(rows); out.mkdir(parents=True,exist_ok=True); df.to_csv(out/'raw.csv',index=False)
    metrics=[c for c in df.columns if c not in ['pilot','scenario','rep','method',*spec]]
    summary=df.groupby(['scenario',*spec,'method'])[metrics].agg(['mean','std','count']); summary.columns=['_'.join(c) for c in summary.columns]; summary.reset_index().to_csv(out/'summary.csv',index=False)
    # paired contrasts against prespecified reference, with Monte Carlo SE
    ref={'spatial':'independent','imputation':'true_geo','machine-learning':'ridge_hill','spillovers':'local_only','optimizer':'plugin'}[name]; contrasts=[]
    for (scenario,method),g in df.groupby(['scenario','method']):
        if method==ref: continue
        baseline=df[(df.scenario==scenario)&(df.method==ref)].set_index('rep'); g=g.set_index('rep')
        for metric in metrics:
            d=g[metric]-baseline[metric]; contrasts.append(dict(scenario=scenario,method=method,reference=ref,metric=metric,mean_difference=d.mean(),mcse=d.std(ddof=1)/np.sqrt(len(d)),n=len(d)))
    pd.DataFrame(contrasts).to_csv(out/'paired.csv',index=False)
    (out/'config.json').write_text(json.dumps(dict(pilot=name,reps=reps,seed=seed,scenarios=spec,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),indent=2))
    print(name,len(df),'rows')
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--pilot',choices=list(SPECS),required=True); p.add_argument('--reps',type=int,default=100); p.add_argument('--seed',type=int,default=20261204); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); assert a.reps>=2; run(a.pilot,a.reps,a.seed,a.out)
