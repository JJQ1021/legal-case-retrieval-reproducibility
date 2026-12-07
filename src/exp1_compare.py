# -*- coding: utf-8 -*-
"""
实验一：检索方法对比。

产出：
  results/exp1_main.csv           主结果（全库检索，full 与 fact 两种字段模式）
  results/exp1_candidate_only.csv 对照：LeCaRD 原始候选内排序设定
  results/exp1_significance.csv   各方法与 dense 的配对检验
  results/exp1_recall_curve.png   召回率随 K 增长曲线
  results/exp1_alpha_dev.csv      alpha 在 dev 上的选择过程
  work/runs_<mode>.json           逐查询检索结果，供后续实验复用

论文用法：召回率曲线论证"多看几页也补不全"；
full 与 fact 的差异论证"检索哪个字段本身是一个需要记载的选择"。
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

import config as C
from evaluate import (bootstrap_ci, eval_run, holm_correction,
                      paired_randomization_test)
from retrievers import fuse_score, topk
from search_runner import all_methods, base_scores, load_all

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Noto Sans CJK SC"]
plt.rcParams["axes.unicode_minus"] = False


def select_alpha(queries, qrels, dev_ids, mode):
    """在 dev 上按 NDCG@30 选 alpha。绝不在 test 上选。"""
    rows = []
    cache = {}
    for qid in tqdm(dev_ids, desc=f"[{mode}] alpha 选择"):
        cache[qid] = base_scores(queries[qid]["text"], mode)
    for a in C.ALPHA_GRID:
        run = {qid: topk(fuse_score(d, s, a), C.TOPK_RETURN)
               for qid, (_, d, s) in cache.items()}
        summary, _ = eval_run(run, qrels, dev_ids)
        rows.append({"mode": mode, "alpha": a, **summary})
    df = pd.DataFrame(rows)
    best = float(df.loc[df[f"ndcg@{C.NDCG_K}"].idxmax(), "alpha"])
    print(f"[{mode}] dev 上最优 alpha = {best}")
    return best, df


def run_mode(queries, qrels, test_ids, mode, alpha, restrict=False):
    runs = {}
    for qid in tqdm(test_ids, desc=f"[{mode}] 检索{'（候选内）' if restrict else '（全库）'}"):
        rd = queries[qid]["candidates"] if restrict else None
        runs[qid] = all_methods(queries[qid]["text"], mode, alpha, restrict_docs=rd)
    return runs


def summarize(runs, qrels, test_ids, mode, tag):
    methods = list(next(iter(runs.values())).keys())
    rows, per_q = [], {}
    for m in methods:
        run_m = {qid: runs[qid][m] for qid in test_ids}
        summary, pq = eval_run(run_m, qrels, test_ids)
        rows.append({"setting": tag, "mode": mode, "method": m, **summary})
        per_q[m] = pq
    return pd.DataFrame(rows), per_q


def significance(per_q, test_ids, mode, metric=None):
    metric = metric or f"ndcg@{C.NDCG_K}"
    base = "dense"
    rows, pvals = [], []
    for m in per_q:
        if m == base:
            continue
        a = [per_q[m][q][metric] for q in test_ids]
        b = [per_q[base][q][metric] for q in test_ids]
        d, p = paired_randomization_test(a, b)
        lo, hi = bootstrap_ci(a, b)
        rows.append({"mode": mode, "metric": metric, "method": m, "vs": base,
                     "diff": d, "ci_low": lo, "ci_high": hi, "p_raw": p})
        pvals.append(p)
    if rows:
        for r, adj in zip(rows, holm_correction(pvals)):
            r["p_holm"] = adj
    return pd.DataFrame(rows)


def recall_curve(runs, qrels, test_ids, mode, alpha):
    ks = [1, 3, 5, 10, 20, 30, 50, 100]
    plt.figure(figsize=(7, 4.5))
    for m in ["bm25", "dense", "sparse", f"fusion(a={alpha})"]:
        ys = []
        for k in ks:
            run_m = {qid: runs[qid][m] for qid in test_ids}
            s, _ = eval_run(run_m, qrels, test_ids, ks=[k], ndcg_k=C.NDCG_K)
            ys.append(s[f"recall@{k}"])
        plt.plot(ks, ys, marker="o", label=m)
    plt.xscale("log")
    plt.xticks(ks, [str(k) for k in ks])
    plt.xlabel("检索返回篇数 K")
    plt.ylabel("相关类案召回率")
    plt.title(f"召回率随检索深度的变化（{mode} 字段，全库检索）")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(C.RESULT_DIR / f"exp1_recall_curve_{mode}.png", dpi=200)
    plt.close()


def main():
    queries, qrels, split = load_all()
    dev_ids, test_ids = split["dev"], split["test"]

    main_rows, cand_rows, sig_rows, alpha_rows = [], [], [], []
    for mode in C.FIELD_MODES:
        alpha, df_alpha = select_alpha(queries, qrels, dev_ids, mode)
        alpha_rows.append(df_alpha)

        runs = run_mode(queries, qrels, test_ids, mode, alpha, restrict=False)
        (C.WORK_DIR / f"runs_{mode}.json").write_text(
            json.dumps(runs, ensure_ascii=False), encoding="utf-8")
        df, per_q = summarize(runs, qrels, test_ids, mode, "全库检索")
        main_rows.append(df)
        sig_rows.append(significance(per_q, test_ids, mode))
        recall_curve(runs, qrels, test_ids, mode, alpha)

        runs_c = run_mode(queries, qrels, test_ids, mode, alpha, restrict=True)
        df_c, _ = summarize(runs_c, qrels, test_ids, mode, "候选内排序")
        cand_rows.append(df_c)

    pd.concat(main_rows).to_csv(C.RESULT_DIR / "exp1_main.csv", index=False, encoding="utf-8-sig")
    pd.concat(cand_rows).to_csv(C.RESULT_DIR / "exp1_candidate_only.csv", index=False, encoding="utf-8-sig")
    pd.concat(sig_rows).to_csv(C.RESULT_DIR / "exp1_significance.csv", index=False, encoding="utf-8-sig")
    pd.concat(alpha_rows).to_csv(C.RESULT_DIR / "exp1_alpha_dev.csv", index=False, encoding="utf-8-sig")
    print("\n实验一完成，结果见 results/")
    print(pd.concat(main_rows).to_string(index=False))


if __name__ == "__main__":
    main()
