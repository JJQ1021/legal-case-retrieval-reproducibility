"""Rebuild descriptive tables from preserved aggregates; no synthetic inference."""
import csv
from decimal import Decimal
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [('bm25','dense'),('rrf(dense+bm25)','dense'),('rrf(dense+bm25)','bm25')]
METRICS = ['recall@30','recall@100','ndcg@30']

def read(path):
    with path.open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def write(path, rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,default=ROOT/'archive/results');ap.add_argument('--output',type=Path,default=ROOT/'reports/archived');args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    records=read(args.input/'exp1_main.csv'); rows=[]; comparisons=[]
    for mode in ['full','fact']:
        data={r['method']:r for r in records if r['mode']==mode}
        for m in ['dense','bm25','rrf(dense+bm25)']:
            r={'mode':mode,'method':m}
            r.update({k:str(Decimal(data[m][k])*100) for k in ['recall@10','recall@30','recall@100']})
            r['ndcg@30']=data[m]['ndcg@30']; rows.append(r)
        for a,b in PAIRS:
            r={'mode':mode,'comparison':a+' minus '+b,'status':'aggregate subtraction only; inference not reconstructed'}
            for k in METRICS:r[k]=str((Decimal(data[a][k])-Decimal(data[b][k]))*(100 if k.startswith('recall') else 1))
            comparisons.append(r)
    write(args.output/'table2.csv',rows);write(args.output/'table3_descriptive.csv',comparisons)
    # Original manuscript values, for a traceable discrepancy log.
    old=[[14.4,12.4,.135],[16.3,17.5,.149],[1.9,5.2,.014]]
    diffs=[]
    for r,values in zip(comparisons[:3],old):
        for k,v in zip(METRICS,values):diffs.append({'comparison':r['comparison'],'metric':k,'manuscript':v,'archive_based':r[k],'archive_minus_manuscript':str(Decimal(r[k])-Decimal(str(v)))})
    write(args.output/'manuscript_discrepancies.csv',diffs)
    print('Wrote descriptive tables and discrepancy log to',args.output)

if __name__=='__main__':main()
