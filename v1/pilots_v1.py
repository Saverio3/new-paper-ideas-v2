"""Exploratory simulation with a known synthetic data-generating process."""
import argparse, itertools, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, scipy


def hill(x): return x/(1+x)

def grid(n=36):
    p=np.array(list(itertools.product(range(6),repeat=2)))[:n]; d=np.abs(p[:,None]-p).sum(2); A=(d==1).astype(float); return A, A/np.maximum(A.sum(1,keepdims=True),1)

def panel(r,n=36,t=104):
    common=r.normal(0,.35,t); x=np.exp(common[None,:]+r.normal(0,.55,(n,t))); return x

def spill(r,strength,targeting,t):
    A,W=grid(); n=len(A); x=panel(r,t=t); h=hill(x); h=(1-targeting)*h+targeting*(W@h); # use transformed exposure directly
    b=2.; theta=strength; y=b*h+theta*(W@h)+r.normal(0,.13,(n,t)); yc=(y-y.mean(1,keepdims=True)).ravel(); hc=h-h.mean(1,keepdims=True)
    q=r.permutation(n); wrong=W[np.ix_(q,q)]; out={}
    for m,ww in [('local_only',None),('correct_network',W),('wrong_network',wrong)]:
        D=hc.ravel()[:,None] if ww is None else np.c_[hc.ravel(),(ww@hc).ravel()]; beta=np.linalg.lstsq(D,yc,rcond=None)[0]; total=beta.sum(); out[m]={'local_abs_error':abs(beta[0]-b),'total_abs_error':abs(total-b-theta),'spillover_abs_error':abs((beta[1] if len(beta)>1 else 0)-theta)}
    return out

SPECS={
'spillovers':(spill,{'strength':[0,.5,1.0],'targeting':[0,.7],'t':[52,104]})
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
