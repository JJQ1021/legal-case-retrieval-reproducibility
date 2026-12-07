# -*- coding: utf-8 -*-
"""
评价指标与统计检验。
论文正文只报 Recall@10/30/100 和 NDCG@30，其余放附录。
"""
import numpy as np

import config as C


def recall_at_k(ranked, rel_docs, k):
    if not rel_docs:
        return np.nan
    return len(set(ranked[:k]) & set(rel_docs)) / len(rel_docs)


def ndcg_at_k(ranked, qrel: dict, k):
    """qrel: {doc_id: 相关等级}。未出现的文书等级记 0。"""
    gains = [qrel.get(d, 0) for d in ranked[:k]]
    dcg = sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(qrel.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else np.nan


def eval_run(run: dict, qrels: dict, qids, ks=None, ndcg_k=None):
    """
    run: {qid: [doc_id 按排序]}
    返回 (汇总均值 dict, 逐查询明细 dict)
    """
    ks = ks or C.EVAL_KS
    ndcg_k = ndcg_k or C.NDCG_K
    per_query = {}
    for qid in qids:
        ranked = run.get(qid, [])
        qrel = qrels.get(qid, {})
        rel = [d for d, v in qrel.items() if v >= C.REL_THRESHOLD]
        m = {f"recall@{k}": recall_at_k(ranked, rel, k) for k in ks}
        m[f"ndcg@{ndcg_k}"] = ndcg_at_k(ranked, qrel, ndcg_k)
        per_query[qid] = m
    keys = list(next(iter(per_query.values())).keys()) if per_query else []
    summary = {k: float(np.nanmean([per_query[q][k] for q in per_query])) for k in keys}
    return summary, per_query


def paired_randomization_test(a_scores, b_scores, n_perm=None, seed=C.RANDOM_SEED):
    """
    配对随机化检验（比 t 检验更稳健，适合小样本）。
    a_scores / b_scores：同一批查询上两个方法的逐查询得分，顺序对齐。
    返回 (均值差, 双侧 p 值)
    """
    n_perm = n_perm or C.N_PERMUTATION
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a_scores, float), np.asarray(b_scores, float)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    if len(a) == 0:
        return np.nan, np.nan
    diff = a - b
    obs = diff.mean()
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    perm = (signs * diff).mean(axis=1)
    p = float((np.abs(perm) >= abs(obs)).mean())
    return float(obs), p


def bootstrap_ci(a_scores, b_scores, n_boot=10000, seed=C.RANDOM_SEED, ci=95):
    """配对 bootstrap，返回均值差的置信区间。"""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a_scores, float), np.asarray(b_scores, float)
    mask = ~(np.isnan(a) | np.isnan(b))
    diff = (a - b)[mask]
    if len(diff) == 0:
        return np.nan, np.nan
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo = float(np.percentile(means, (100 - ci) / 2))
    hi = float(np.percentile(means, 100 - (100 - ci) / 2))
    return lo, hi


def holm_correction(pvals):
    """Holm 多重比较校正，返回校正后 p 值（与输入顺序对齐）。"""
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    adj = [0.0] * n
    prev = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (n - rank) * pvals[i])
        prev = max(prev, val)
        adj[i] = prev
    return adj
