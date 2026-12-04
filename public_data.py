"""Download public Figshare metadata/data, audit schema, test fixed-share imputation if identifiable. No causal claims."""
import hashlib,json,urllib.request, pathlib, re, zipfile
import pandas as pd,numpy as np
out=pathlib.Path('public_audit'); out.mkdir(exist_ok=True)
def get(url):
    with urllib.request.urlopen(url,timeout=90) as r: return r.read()
def norm(s): return re.sub(r'[^A-Z0-9]+','_',str(s).upper()).strip('_')
def audit(df,name):
    df.columns=[norm(c) for c in df.columns]; info={'file':name,'rows':len(df),'columns':list(df.columns)}
    def pick(options): return next((x for x in options if x in df),None)
    brand=pick(['BRAND_ID','BRAND','CLIENT_ID','CUSTOMER_ID','MERCHANT_ID','ACCOUNT_ID','COMPANY_ID','BRAND_NAME']); geo=pick(['TERRITORY','COUNTRY','REGION','MARKET','COUNTRY_CODE','TERRITORY_CODE']); date=pick(['DATE','DAY','REPORT_DATE','TRANSACTION_DATE']); spend=[c for c in df if c.endswith('_SPEND')]; info.update(brand=brand,geo=geo,date=date,spend=spend)
    if not (brand and geo and date and spend): return info,[]
    # Within brand only; shares estimated on earlier half of dates; test on later half.
    df=df.dropna(subset=[brand,geo,date]).copy(); df[date]=pd.to_datetime(df[date],errors='coerce'); df=df.dropna(subset=[date]); df[date]=df[date].dt.to_period('W').dt.start_time
    results=[]
    for c in spend:
        d=df[[brand,geo,date,c]].copy(); d[c]=pd.to_numeric(d[c],errors='coerce'); d=d.dropna(subset=[c]); d=d[d[c]>=0]
        for b,g in d.groupby(brand):
            mat=g.pivot_table(index=date,columns=geo,values=c,aggfunc='sum').sort_index(); mat=mat.dropna() # do not silently treat missing as zero
            if mat.shape[0]<20 or mat.shape[1]<2: continue
            k=len(mat)//2; train=mat.iloc[:k]; test=mat.iloc[k:]; active=train.sum()>0; train=train.loc[:,active]; test=test.loc[:,active]
            if train.shape[1]<2 or test.to_numpy().sum()<=0: continue
            w=train.sum()/train.to_numpy().sum(); pred=test.sum(axis=1).to_numpy()[:,None]*w.to_numpy(); actual=test.to_numpy(); results.append({'file':name,'brand':str(b),'channel':c,'geos':len(w),'test_weeks':len(test),'weighted_abs_error_pct':100*np.abs(actual-pred).sum()/actual.sum()})
    return info,results
try:
    meta=json.loads(get('https://api.figshare.com/v2/articles/25314841/versions/2')); (out/'metadata.json').write_text(json.dumps(meta,indent=2)); infos=[]; results=[]
    for f in meta.get('files',[]):
        if f['size']>150_000_000: continue
        suffix=pathlib.Path(f['name']).suffix.lower()
        if suffix not in ('.csv','.xlsx','.zip','.tsv'): continue
        blob=get(f['download_url']); sha=hashlib.sha256(blob).hexdigest(); import io
        frames=[]
        if suffix=='.zip':
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                for member in z.infolist():
                    if member.file_size>200_000_000: continue
                    if member.filename.lower().endswith('.csv'): frames.append((member.filename,pd.read_csv(z.open(member),low_memory=False)))
        elif suffix=='.xlsx': frames=list(pd.read_excel(io.BytesIO(blob),sheet_name=None).items())
        else: frames=[(f['name'],pd.read_csv(io.BytesIO(blob),sep='\t' if suffix=='.tsv' else ',',low_memory=False))]
        for name,df in frames:
            info,res=audit(df,name); info['sha256_source']=sha; infos.append(info); results+=res
    (out/'schema.json').write_text(json.dumps(infos,indent=2)); pd.DataFrame(results,columns=['file','brand','channel','geos','test_weeks','weighted_abs_error_pct']).to_csv(out/'imputation_audit.csv',index=False)
    (out/'status.json').write_text(json.dumps({'status':'completed' if results else 'schema_only_no_eligible_panels','eligible_panels':len(results),'warning':'Observed spending reconstruction only; not causal. Check currency consistency, channel units, and geographic semantics before interpretation.'},indent=2))
except Exception as e:
    (out/'status.json').write_text(json.dumps({'status':'failed','error':repr(e)},indent=2)); raise
