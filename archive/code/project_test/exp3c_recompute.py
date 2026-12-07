# -*- coding: utf-8 -*-
"""
读取人工标注表 results/exp3c_annotate.xlsx，只保留"跨档"和"同档"两行都标为 1 的配对，
重算跨档 vs 同档的配对检验。
"""
import pandas as pd

import config as C
from evaluate import bootstrap_ci, paired_randomization_test

ANNO = C.RESULT_DIR / "exp3c_annotate.xlsx"
LABEL = "人工标注(1/0)"


def main():
    raw = pd.read_csv(C.RESULT_DIR / "exp3c_raw.csv")
    raw["qid"] = raw["qid"].astype(str)
    an = pd.read_excel(ANNO, sheet_name="标注")
    an["qid"] = an["qid"].astype(str)

    filled = an[LABEL].notna() & (an[LABEL].astype(str).str.strip() != "")
    print(f"标注表共 {len(an)} 行，已填写 {filled.sum()} 行")
    if filled.sum() == 0:
        print("还没有填写人工标注，请先完成标注表。")
        return
    if filled.sum() < len(an):
        print(f"注意：还有 {len(an) - filled.sum()} 行未填写，未填写的配对会被剔除。")

    an["valid"] = an[LABEL].astype(str).str.strip().isin(["1", "1.0"])
    pair_ok = an.groupby(["qid", "要素"])["valid"].agg(lambda s: s.all() and len(s) == 2)
    keep = set(pair_ok[pair_ok].index)

    print("\n人工核查结果：")
    for elem, g in an.groupby("要素"):
        tot = g["qid"].nunique()
        kept = sum(1 for _, e in keep if e == elem)
        print(f"  {elem}：{tot} 对，保留 {kept} 对，剔除 {tot - kept} 对")

    raw["keep"] = [(q, e) in keep for q, e in zip(raw["qid"], raw["element"])]
    sub = raw[raw["keep"]]

    rows = []
    print("\n核查后配对检验（跨档 − 同档，负值表示跨档改动让结果变化更大）：")
    for elem in ["金额", "伤情", "血液酒精"]:
        for m in ["bm25", "dense", "rrf(dense+bm25)"]:
            piv = sub[(sub.element == elem) & (sub.method == m)].pivot(
                index="qid", columns="condition", values="jaccard").dropna()
            if len(piv) < 5:
                print(f"  {elem:5s} {m:16s} 样本不足（n={len(piv)}），仅作描述")
                continue
            a, b = piv["跨档(决定性)"].values, piv["同档(对照)"].values
            d, p = paired_randomization_test(a, b)
            lo, hi = bootstrap_ci(a, b)
            print(f"  {elem:5s} {m:16s} n={len(piv):3d}  跨档保留 {a.mean():.4f}  "
                  f"同档保留 {b.mean():.4f}  差值 {d:+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}")
            rows.append({"要素": elem, "方法": m, "n": len(piv),
                         "跨档保留": a.mean(), "同档保留": b.mean(),
                         "差值": d, "CI下": lo, "CI上": hi, "p": p})

    # 三类要素合并：每个 (查询, 要素) 视为一对，提高统计功效
    print("\n三类要素合并（金额 + 伤情 + 血液酒精）：")
    sub2 = sub.assign(pair=sub["qid"] + "_" + sub["element"])
    for m in ["bm25", "dense", "rrf(dense+bm25)"]:
        piv = sub2[sub2.method == m].pivot(index="pair", columns="condition",
                                           values="jaccard").dropna()
        a, b = piv["跨档(决定性)"].values, piv["同档(对照)"].values
        d, p = paired_randomization_test(a, b)
        lo, hi = bootstrap_ci(a, b)
        print(f"  合计   {m:16s} n={len(piv):3d}  跨档保留 {a.mean():.4f}  "
              f"同档保留 {b.mean():.4f}  差值 {d:+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}")
        rows.append({"要素": "合计", "方法": m, "n": len(piv),
                     "跨档保留": a.mean(), "同档保留": b.mean(),
                     "差值": d, "CI下": lo, "CI上": hi, "p": p})

    if rows:
        pd.DataFrame(rows).to_csv(C.RESULT_DIR / "exp3c_final.csv",
                                  index=False, encoding="utf-8-sig")
        print("\n结果已保存到 results/exp3c_final.csv")


if __name__ == "__main__":
    main()
