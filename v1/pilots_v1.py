"""Exploratory simulation with a known synthetic data-generating process."""
import argparse, itertools, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, scipy


def hill(x): return x/(1+x)

def rmse(a,b): return float(np.sqrt(np.mean((a-b)**2)))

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

def imputation(r,variation,t,hetero):
    n=36; p=r.lognormal(0,.45,n); p/=p.sum(); national=np.exp(r.normal(0,.45,t)); latent=r.normal(0,variation,(n,t)); weights=p[:,None]*np.exp(latent); weights/=weights.sum(0); x=weights*national*n; imp=p[:,None]*national*n; assert np.allclose(x.sum(0),imp.sum(0)); b=2*np.exp(r.normal(0,hetero,n)); y=b[:,None]*hill(x)+r.normal(0,.15,(n,t)); truth=np.mean(b[:,None]*hill(x))
    # fit an intercept for each geo, using known transform; national model uses per-geo average spend
    def fit(z):
        h=hill(z); hc=h-h.mean(1,keepdims=True); yc=y-y.mean(1,keepdims=True); bh=np.maximum(0,(hc*yc).sum(1)/np.maximum((hc**2).sum(1),1e-10)); return bh
    out={}
    for name,z in [('true_geo',x),('population_imputed',imp)]:
        bh=fit(z); out[name]={'contribution_abs_pct_error':100*abs(np.mean(bh[:,None]*hill(z))-truth)/truth,'coef_rmse':rmse(bh,b),'regret_pct':regret(b,alloc(bh))}
    hn=hill(x.mean(0)); yn=y.mean(0); bn=max(0,np.cov(hn,yn,ddof=0)[0,1]/np.var(hn)); out['national']={'contribution_abs_pct_error':100*abs(np.mean(bn*hn)-truth)/truth,'coef_rmse':rmse(np.full(n,bn),b),'regret_pct':regret(b,np.ones(n))}; return out

SPECS={
'imputation':(imputation,{'variation':[0,.4,1.0],'t':[52,104],'hetero':[0,.5]})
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
