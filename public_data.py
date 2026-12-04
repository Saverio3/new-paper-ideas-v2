"""Download public Figshare metadata/data, audit schema, test fixed-share imputation if identifiable. No causal claims."""
import hashlib,json,urllib.request, pathlib, re, zipfile
import pandas as pd,numpy as np
out=pathlib.Path('public_audit'); out.mkdir(exist_ok=True)
def get(url):
    with urllib.request.urlopen(url,timeout=90) as r: return r.read()
def norm(s): return re.sub(r'[^A-Z0-9]+','_',str(s).upper()).strip('_')
def audit(df, name):
    df.columns = [norm(c) for c in df.columns]
    info = {'file': name, 'rows': len(df), 'columns': list(df.columns)}
    def pick(options):
        return next((column for column in options if column in df), None)

    brand = pick(['ORGANISATION_ID', 'BRAND_ID', 'BRAND', 'CLIENT_ID', 'CUSTOMER_ID', 'MERCHANT_ID', 'ACCOUNT_ID', 'COMPANY_ID', 'BRAND_NAME'])
    geo = pick(['TERRITORY_NAME', 'TERRITORY', 'COUNTRY', 'REGION', 'MARKET', 'COUNTRY_CODE', 'TERRITORY_CODE'])
    date = pick(['DATE_DAY', 'DATE', 'DAY', 'REPORT_DATE', 'TRANSACTION_DATE'])
    currency = pick(['CURRENCY_CODE', 'CURRENCY'])
    spend = [column for column in df if column.endswith('_SPEND')]
    info.update(brand=brand, geo=geo, date=date, currency=currency, spend=spend)
    if not (brand and geo and date and currency and spend):
        return info, []

    df = df.dropna(subset=[brand, geo, date, currency]).copy()
    df[currency] = df[currency].astype(str).str.strip().str.upper()
    df = df[df[currency].ne('')].copy()
    df[date] = pd.to_datetime(df[date], errors='coerce')
    df = df.dropna(subset=[date])
    df[date] = df[date].dt.to_period('W').dt.start_time

    results = []
    for channel in spend:
        data = df[[brand, geo, date, currency, channel]].copy()
        data[channel] = pd.to_numeric(data[channel], errors='coerce')
        data = data[data[channel].ge(0)]
        for (brand_id, currency_code), group in data.groupby([brand, currency]):
            # Only compare territories recorded in the same currency.
            weekly = group.pivot_table(index=date, columns=geo, values=channel, aggfunc='sum')
            weekly = weekly.sort_index().dropna()
            if weekly.shape[0] < 20 or weekly.shape[1] < 2:
                continue
            split = len(weekly) // 2
            train = weekly.iloc[:split]
            active = train.sum().gt(0)
            train = train.loc[:, active]
            test = weekly.iloc[split:, active.to_numpy()]
            actual = test.to_numpy()
            if train.shape[1] < 2 or actual.sum() <= 0:
                continue

            shares = train.sum() / train.to_numpy().sum()
            predicted = actual.sum(axis=1)[:, None] * shares.to_numpy()
            results.append({
                'file': name,
                'brand': str(brand_id),
                'currency': currency_code,
                'channel': channel,
                'geos': len(shares),
                'test_weeks': len(test),
                'weighted_abs_error_pct': 100 * np.abs(actual - predicted).sum() / actual.sum(),
            })
    return info, results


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
    (out/'schema.json').write_text(json.dumps(infos,indent=2)); pd.DataFrame(results,columns=['file','brand','currency','channel','geos','test_weeks','weighted_abs_error_pct']).to_csv(out/'imputation_audit.csv',index=False)
    (out/'status.json').write_text(json.dumps({'status':'completed' if results else 'schema_only_no_eligible_panels','eligible_panels':len(results),'warning':'Observed spending reconstruction only; not causal. Check currency consistency, channel units, and geographic semantics before interpretation.'},indent=2))
except Exception as e:
    (out/'status.json').write_text(json.dumps({'status':'failed','error':repr(e)},indent=2)); raise
