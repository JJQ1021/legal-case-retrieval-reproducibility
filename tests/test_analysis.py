"""Small mathematical fixtures, not manuscript experimental observations."""
import csv,itertools,json,math,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from evaluate import recall_at_k,ndcg_at_k
from inference import randomization,bootstrap,holm

class AnalysisTests(unittest.TestCase):
    def test_metrics_known_ranking(self):
        self.assertEqual(recall_at_k(['b','a'],['a','c'],1),0)
        self.assertEqual(recall_at_k(['b','a'],['a','c'],2),.5)
        q={'a':3,'b':1}
        self.assertAlmostEqual(ndcg_at_k(['a','b'],q,2),1)
        self.assertAlmostEqual(ndcg_at_k(['b','a'],q,2),(1+7/math.log2(3))/(7+1/math.log2(3)))
    def test_randomization_against_exact(self):
        exact=sum(abs(sum(s)/3)>=1 for s in itertools.product([-1,1],repeat=3))/8
        _,p,_=randomization([1,1,1],[0,0,0],10000)
        self.assertAlmostEqual(p,exact,delta=.02)
        self.assertEqual(randomization([0,0],[0,0])[1],1)
    def test_bootstrap_and_invalid_pairs(self):
        self.assertEqual(bootstrap([.5,.5],[0,0]),(.5,.5))
        with self.assertRaises(ValueError):randomization([1],[1,2])
        with self.assertRaises(ValueError):randomization([np.nan],[0])
    def test_holm(self):
        np.testing.assert_allclose(holm([.01,.04,.03]),[.03,.06,.06])
    def test_table_pipeline_and_duplicate_rejection(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            runs={q:{m:['a','b'] for m in ['bm25','dense','rrf(dense+bm25)']} for q in ['q1','q2']}
            for name,obj in [('runs',runs),('qrels',{'q1':{'a':3,'b':0},'q2':{'a':2,'b':1}}),('split',{'test':['q2','q1'],'dev':['q3']})]:(p/(name+'.json')).write_text(json.dumps(obj))
            cmd=[sys.executable,str(ROOT/'scripts/evaluate_saved_runs.py'),'--runs',str(p/'runs.json'),'--qrels',str(p/'qrels.json'),'--split',str(p/'split.json'),'--output',str(p/'out'),'--resamples','100']
            subprocess.run(cmd,check=True,capture_output=True)
            with (p/'out/table3.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),9);self.assertTrue(all(float(r['difference'])==0 and float(r['p_holm_9'])==1 and int(r['n'])==2 for r in rows))
            runs['q1']['dense']=['a','a'];(p/'runs.json').write_text(json.dumps(runs))
            self.assertNotEqual(subprocess.run(cmd,capture_output=True).returncode,0)
    def test_archive_generator(self):
        with tempfile.TemporaryDirectory() as d:
            subprocess.run([sys.executable,str(ROOT/'scripts/rebuild_tables.py'),'--output',d],check=True,capture_output=True)
            with (Path(d)/'method_differences.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertAlmostEqual(float(rows[0]['recall@30']),13.38791699475622)
            self.assertAlmostEqual(float(rows[2]['recall@100']),4.50910038604649)

if __name__=='__main__':unittest.main()
