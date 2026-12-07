"""Compute both tables and all nine tests from identical held-out query IDs."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from evaluate import recall_at_k,ndcg_at_k
from inference import randomization,bootstrap,holm

METHODS=['bm25','dense','rrf(dense+bm25)']
METRICS=['recall@10','recall@30','recall@100','ndcg@30']
PAIRS=[('bm25','dense'),('rrf(dense+bm25)','dense'),('rrf(dense+bm25)','bm25')]

def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--qrels',type=Path,required=True);p.add_argument('--split',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=42);p.add_argument('--resamples',type=int,default=10000);a=p.parse_args()
    runs=json.loads(a.runs.read_text());qrels=json.loads(a.qrels.read_text());split=json.loads(a.split.read_text())
    ids=sorted(split['test'])
    if not ids or len(ids)!=len(set(ids)) or set(ids)&set(split['dev']):raise ValueError('Invalid dev/test split')
    per={m:[] for m in METHODS};export=[]
    for q in ids:
        qr=qrels[q];rel=[d for d,g in qr.items() if g>=2]
        if not rel:raise ValueError(f'No relevant labels for {q}; resolve common evaluation set explicitly')
        for m in METHODS:
            ranked=runs[q][m]
            if len(set(ranked))!=len(ranked):raise ValueError('Duplicate document IDs')
            vals=[recall_at_k(ranked,rel,k) for k in [10,30,100]]+[ndcg_at_k(ranked,qr,30)]
            if not np.isfinite(vals).all():raise ValueError('Nonfinite metric')
            per[m].append(vals);export.append({'qid':q,'method':m,**dict(zip(METRICS,vals))})
    per={m:np.asarray(v) for m,v in per.items()};means={m:per[m].mean(axis=0) for m in METHODS}
    stats=[]
    for x,y in PAIRS:
        for k in METRICS[1:]:
            i=METRICS.index(k);d,p,b=randomization(per[x][:,i],per[y][:,i],a.resamples,a.seed);lo,hi=bootstrap(per[x][:,i],per[y][:,i],a.resamples,a.seed)
            assert np.isclose(d,means[x][i]-means[y][i],rtol=0,atol=1e-12)
            stats.append({'a':x,'b':y,'metric':k,'n':len(ids),'difference':d,'ci_low':lo,'ci_high':hi,'p_raw':p,'extreme_count':b})
    for r,p in zip(stats,holm([r['p_raw'] for r in stats])):r['p_holm_9']=p
    a.output.mkdir(parents=True,exist_ok=True)
    write(a.output/'per_query_metrics.csv',export)
    write(a.output/'table2.csv',[{'method':m,'n':len(ids),**dict(zip(METRICS,v))} for m,v in means.items()])
    write(a.output/'table3.csv',stats)
    metadata={'test_ids':ids,'n_dev':len(split['dev']),'n_test':len(ids),'seed':a.seed,'resamples':a.resamples,'holm_family':'nine tests within this field mode; full primary, fact exploratory','recall_units':'proportion; multiply differences by 100 for percentage points','inputs_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [a.runs,a.qrels,a.split]},'numpy':np.__version__,'python':sys.version}
    (a.output/'evaluation_metadata.json').write_text(json.dumps(metadata,indent=2))
    print('Evaluated',len(ids),'aligned queries; wrote tables and audit metadata')

if __name__=='__main__':main()
