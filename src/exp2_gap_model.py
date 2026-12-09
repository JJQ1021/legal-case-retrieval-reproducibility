# -*- coding: utf-8 -*-
"""
实验二补充：直接检验论文 4.3 节陈述的假设——语义检索相对词法检索的差距是否随法律要素密度扩大。

原 exp2_anchor.py 的回归因变量是 fusion(a) − dense（稠密 + 学习型稀疏的分数融合相对稠密的增益），
与论文表述的“语义检索落后于词法检索的幅度”不是同一个量。本脚本改用 dense − bm25 的 NDCG@30 差值，
样本、字段模式和要素抽取规则与 exp2_anchor.py 完全相同。

产出：results/exp2_gap_model.txt
  模型 A：gap ~ 决定性要素密度 + 查询长度 + 罪名（与原回归同一组控制变量）
  模型 B：gap ~ 决定性要素密度 + 查询长度（不控制罪名；稳健性）
  Spearman：决定性要素密度、法定数量要素密度 与 gap 的秩相关
"""
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config as C
from anchors import anchor_stats, extract
from evaluate import eval_run
from search_runner import load_all

MODE = "fact"                     # 与 exp2_anchor.py 一致
METRIC = f"ndcg@{C.NDCG_K}"
BAC = re.compile(r"\d+(?:\.\d+)?\s*(?:毫克|mg)\s*[／/]\s*100\s*(?:毫升|ml)", re.I)


def quantitative_density(text):
    """法定数量要素：金额、毒品等重量、伤情等级、血液酒精含量（每百字个数）。"""
    f = extract(text)
    weights = [w for w in f["重量"] if not w.rstrip().endswith("升")]
    n = len(f["金额"]) + len(f["伤情"]) + len(weights) + len(BAC.findall(text))
    return n / max(len(text), 1) * 100


def main():
    import statsmodels.api as sm
    queries, qrels, split = load_all()
    ids = split["test"]
    runs = json.loads((C.WORK_DIR / f"runs_{MODE}.json").read_text(encoding="utf-8"))
    pq = {m: eval_run({q: runs[q][m] for q in ids}, qrels, ids)[1]
          for m in ["dense", "bm25", "rrf(dense+bm25)"]}

    rows = []
    for q in ids:
        st = anchor_stats(queries[q]["text"])
        rows.append({"qid": q, "crime": queries[q].get("crime", ""),
                     "decisive_density": st["decisive_density"], "query_len": st["query_len"],
                     "quant_density": quantitative_density(queries[q]["text"]),
                     "gap_dense_bm25": pq["dense"][q][METRIC] - pq["bm25"][q][METRIC],
                     "gap_dense_rrf": pq["dense"][q][METRIC] - pq["rrf(dense+bm25)"][q][METRIC]})
    df = pd.DataFrame(rows)
    y = df["gap_dense_bm25"]

    out = [f"字段 {MODE}，指标 {METRIC}，test 查询 n={len(df)}，罪名类别数 {df.crime.nunique()}",
           f"gap = dense − bm25，均值 {y.mean():+.4f}", ""]

    XA = pd.get_dummies(df[["decisive_density", "query_len", "crime"]],
                        columns=["crime"], drop_first=True).astype(float)
    XB = df[["decisive_density", "query_len"]].astype(float)
    for name, X in [("模型 A（控制罪名）", XA), ("模型 B（不控制罪名）", XB)]:
        r = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HC3")
        out += [f"{name}：decisive_density 系数 {r.params['decisive_density']:+.4f}，"
                f"HC3 标准误 {r.bse['decisive_density']:.4f}，p = {r.pvalues['decisive_density']:.3f}，"
                f"95% CI [{r.conf_int().loc['decisive_density', 0]:+.4f}, "
                f"{r.conf_int().loc['decisive_density', 1]:+.4f}]，df_resid = {r.df_resid:.0f}",
                str(r.summary()), ""]

    out.append("Spearman 秩相关：")
    for x in ["decisive_density", "quant_density"]:
        for g in ["gap_dense_bm25", "gap_dense_rrf"]:
            rho, p = spearmanr(df[x], df[g])
            out.append(f"  {x} vs {g}: rho = {rho:+.3f}, p = {p:.3f}")
    out.append(f"\n含法定数量要素的查询：{(df.quant_density > 0).sum()} / {len(df)}")

    (C.RESULT_DIR / "exp2_gap_model.txt").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(l for l in out if "\n" not in l))


if __name__ == "__main__":
    main()
