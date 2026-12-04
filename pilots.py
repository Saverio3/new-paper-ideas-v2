"""Exploratory simulation with a known synthetic data-generating process."""
import argparse, itertools, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, scipy
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge


def hill(x): return x/(1+x)

def rmse(a,b): return float(np.sqrt(np.mean((a-b)**2)))

def ml(r,confounding,shift,noise):
    n=650; z=r.normal(size=n); x=np.exp(.35*r.normal(size=n)+confounding*.55*z); t=np.arange(n); season=np.sin(t*2*np.pi/52); y=2*hill(x)+.65*z+.3*season+r.normal(0,noise,n); X=np.c_[x,z,season]; train=np.arange(450); test=np.arange(450,n); Xtest=X[test]; base=Xtest.copy(); changed=base.copy(); changed[:,0]*=shift; truth=2*(hill(changed[:,0])-hill(base[:,0])); out={}
    models={'ridge_raw':Ridge(alpha=1),'ridge_hill':Ridge(alpha=1),'random_forest':RandomForestRegressor(n_estimators=60,min_samples_leaf=8,random_state=42,n_jobs=1),'boosting':HistGradientBoostingRegressor(max_iter=70,min_samples_leaf=15,random_state=42)}
    for m,model in models.items():
        def f(a):
            a=a.copy();
            if m=='ridge_hill': a[:,0]=hill(a[:,0])
            return a
        model.fit(f(X[train]),y[train]); pred=model.predict(f(base)); delta=model.predict(f(changed))-pred; out[m]={'prediction_rmse':rmse(pred,y[test]),'counterfactual_rmse':rmse(delta,truth),'lift_bias':float(np.mean(delta-truth))}
    return out

SPECS={
'machine-learning':(ml,{'confounding':[0,.8],'shift':[1.2,2.0],'noise':[.15,.4]})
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
