# -*- coding: utf-8 -*-
"""
实验二：锚点分组分析。检验"遗漏是否集中在含精确要素的案件上"。

产出：
  results/exp2_anchor_groups.csv     分组后各方法表现
  results/exp2_regression.txt        控制查询长度与罪名后的回归
  results/exp2_anchor_sample.csv     锚点抽取的人工核验样本（必须核验）
  results/exp2_anchor_group.png      分组柱状图
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from anchors import anchor_stats
from evaluate import eval_run, paired_randomization_test
from search_runner import load_all

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Noto Sans CJK SC"]
plt.rcParams["axes.unicode_minus"] = False

MODE = "fact"          # 分组分析用哪个字段模式，两种都可以，论文报其中一种
METRIC = f"ndcg@{C.NDCG_K}"


def load_runs(mode):
    path = C.WORK_DIR / f"runs_{mode}.json"
    if not path.exists():
        raise SystemExit("请先运行 exp1_compare.py 生成 runs_*.json")
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    queries, qrels, split = load_all()
    test_ids = split["test"]
    runs = load_runs(MODE)
    methods = list(next(iter(runs.values())).keys())

    # --- 逐查询指标 ---
    per_q = {}
    for m in methods:
        _, pq = eval_run({q: runs[q][m] for q in test_ids}, qrels, test_ids)
        per_q[m] = pq

    # --- 锚点特征 ---
    rows = []
    for qid in test_ids:
        st = anchor_stats(queries[qid]["text"])
        row = {"qid": qid, "crime": queries[qid].get("crime", ""),
               **{k: v for k, v in st.items() if k != "anchors"}}
        for m in methods:
            row[m] = per_q[m][qid][METRIC]
        rows.append(row)
    df = pd.DataFrame(rows)

    # --- 分组：按决定性锚点密度四分位 ---
    df["group"] = pd.qcut(df["decisive_density"], q=4,
                          labels=["很低", "较低", "较高", "很高"], duplicates="drop")
    grouped = df.groupby("group", observed=True)[methods].mean().reset_index()

    # 稠密检索与 BM25、融合的差距，按组
    key_fusion = [m for m in methods if m.startswith("fusion")][0]
    grouped["dense-bm25"] = grouped["dense"] - grouped["bm25"]
    grouped["fusion-dense"] = grouped[key_fusion] - grouped["dense"]
    grouped.to_csv(C.RESULT_DIR / "exp2_anchor_groups.csv", index=False, encoding="utf-8-sig")

    # --- 二分组的显著性 ---
    hi = df[df["has_decisive"] == 1]
    lo = df[df["has_decisive"] == 0]
    lines = [f"指标：{METRIC}，字段模式：{MODE}",
             f"含决定性锚点查询 {len(hi)} 个，不含 {len(lo)} 个", ""]
    for m in methods:
        if m == "dense":
            continue
        d_hi, p_hi = paired_randomization_test(hi[m].values, hi["dense"].values)
        d_lo, p_lo = paired_randomization_test(lo[m].values, lo["dense"].values)
        lines.append(f"{m} 相对 dense：含锚点组 {d_hi:+.4f} (p={p_hi:.4f})，"
                     f"不含组 {d_lo:+.4f} (p={p_lo:.4f})")

    # --- 回归：控制查询长度与罪名 ---
    try:
        import statsmodels.api as sm
        y = df[key_fusion] - df["dense"]           # 融合相对稠密的增益
        X = pd.get_dummies(df[["decisive_density", "query_len", "crime"]],
                           columns=["crime"], drop_first=True).astype(float)
        X = sm.add_constant(X)
        model = sm.OLS(y, X, missing="drop").fit()
        lines += ["", "回归：融合相对稠密的增益 ~ 决定性锚点密度 + 查询长度 + 罪名",
                  str(model.summary())]
    except ImportError:
        lines.append("\n未安装 statsmodels，跳过回归。pip install statsmodels 后重跑")

    (C.RESULT_DIR / "exp2_regression.txt").write_text("\n".join(lines), encoding="utf-8")

    # --- 图 ---
    ax = grouped.set_index("group")[["bm25", "dense", key_fusion]].plot(
        kind="bar", figsize=(7, 4.5), rot=0)
    ax.set_xlabel("查询中决定性法律要素的密度")
    ax.set_ylabel(METRIC)
    ax.set_title("不同要素密度下各检索方法的表现")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(C.RESULT_DIR / "exp2_anchor_group.png", dpi=200)
    plt.close()

    # --- 人工核验样本 ---
    sample = df.sample(min(40, len(df)), random_state=C.RANDOM_SEED)
    ver = [{"qid": r.qid,
            "查询前200字": queries[r.qid]["text"][:200],
            "抽取到的锚点": "; ".join(f"{k}:{v}" for k, v in
                                 anchor_stats(queries[r.qid]["text"])["anchors"]),
            "抽取是否正确(人工填 1/0)": "",
            "漏抽的要素(人工填)": ""} for r in sample.itertuples()]
    pd.DataFrame(ver).to_csv(C.RESULT_DIR / "exp2_anchor_sample.csv",
                             index=False, encoding="utf-8-sig")

    print(grouped.to_string(index=False))
    print("\n实验二完成。请务必打开 results/exp2_anchor_sample.csv 人工核验锚点抽取准确率。")


if __name__ == "__main__":
    main()
