# -*- coding: utf-8 -*-
"""
实验三（查询端阈值配对）：重建论文 4.4 节所用的 exp3c_raw.csv / exp3c_examples.csv。

原仓库缺少生成这两个文件的脚本，本脚本按原输出文件的结构和论文 3.3、4.4 节的描述重写：
  金额     跨档：第一个金额 ×10            同档：同一金额 ×1.1
  伤情     跨档：轻伤二级 -> 重伤二级       同档：轻伤二级 -> 轻伤一级
  血液酒精 跨档：所有血液酒精含量 -> 60     同档：所有血液酒精含量 ×0.8
  日期     无关：第一个“某年某月”的月份 +1（12 月改为 11 月）
对每个查询原文与改写文本分别检索全库，比较前 30 名的 Jaccard 重合度。

环境变量：
  EXP3C_MODE     检索字段，默认 full（与表 2–4 一致）
  EXP3C_QUERIES  all（默认，与原实验一致：无调参，全部查询可用）或 test

产出（写入 LEGAL_IR_RESULTS）：
  exp3c_raw.csv            qid, element, condition, method, jaccard
  exp3c_examples.csv       qid, 罪名, 要素, 条件, 改动内容（供 exp3c_annotate_helper.py 使用）
  exp3c_month_summary.csv  改月份对照的均值（论文中“约 94%–97%”一句）
  exp3c_run_meta.json      运行参数
"""
import json
import os
import re

import numpy as np
import pandas as pd
from tqdm import tqdm

import config as C
from retrievers import fuse_rrf, topk
from search_runner import base_scores, load_all

MODE = os.environ.get("EXP3C_MODE", "full")
QSET = os.environ.get("EXP3C_QUERIES", "all")
K = 30
METHODS = ["bm25", "dense", "rrf(dense+bm25)"]

AMOUNT = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(万元|元)")
BAC = re.compile(r"(\d+(?:\.\d+)?)(\s*(?:毫克|mg)\s*[／/]\s*100\s*(?:毫升|ml|mL|ML))", re.I)
MONTH = re.compile(r"(\d{4})年(\d{1,2})月")
CROSS, WITHIN, IRRELEVANT = "跨档(决定性)", "同档(对照)", "改月份(无关)"


def fmt(x):
    x = round(x, 2)
    return str(int(x)) if float(x).is_integer() else f"{x:.2f}".rstrip("0").rstrip(".")


def amount_pair(text):
    m = AMOUNT.search(text)
    if not m:
        return None
    raw, num, unit = m.group(0), float(m.group(1).replace(",", "")), m.group(2)
    out = {}
    for cond, f in [(CROSS, 10), (WITHIN, 1.1)]:
        new = f"{fmt(num * f)}{unit}"
        out[cond] = (text.replace(raw, new), f"{raw} -> {new}")
    return out


def injury_pair(text):
    if "轻伤二级" not in text:
        return None
    return {CROSS: (text.replace("轻伤二级", "重伤二级"), "轻伤二级 -> 重伤二级"),
            WITHIN: (text.replace("轻伤二级", "轻伤一级"), "轻伤二级 -> 轻伤一级")}


def bac_pair(text):
    vals = [float(m.group(1)) for m in BAC.finditer(text)]
    if not vals:
        return None
    cross = BAC.sub(lambda m: "60" + m.group(2), text)
    within = BAC.sub(lambda m: fmt(float(m.group(1)) * 0.8) + m.group(2), text)
    note = "（仍高于入罪界限）" if all(v * 0.8 >= 80 for v in vals) else "（注意：有数值降至80以下，需人工判断）"
    return {CROSS: (cross, f"{vals} -> 60（低于入罪界限）"),
            WITHIN: (within, f"{vals} -> ×0.8{note}")}


def month_change(text):
    m = MONTH.search(text)
    if not m:
        return None
    y, mo = m.group(1), int(m.group(2))
    new = f"{y}年{mo + 1 if mo < 12 else 11}月"
    return {IRRELEVANT: (text.replace(m.group(0), new), f"{m.group(0)} -> {new}")}


ELEMENTS = [("金额", amount_pair), ("伤情", injury_pair), ("血液酒精", bac_pair), ("日期", month_change)]


def rankings(text):
    bm25_doc, dense_doc, _ = base_scores(text, MODE)
    return {"bm25": topk(bm25_doc, K), "dense": topk(dense_doc, K),
            "rrf(dense+bm25)": topk(fuse_rrf(dense_doc, bm25_doc), K)}


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def main():
    queries, _, split = load_all()
    qids = sorted(queries) if QSET == "all" else sorted(split["test"])
    raw_rows, ex_rows = [], []
    for qid in tqdm(qids, desc=f"exp3c [{MODE}/{QSET}]"):
        text, crime = queries[qid]["text"], queries[qid].get("crime", "")
        variants = []
        for elem, fn in ELEMENTS:
            res = fn(text)
            if res:
                variants += [(elem, cond, t, ch) for cond, (t, ch) in res.items() if t != text]
        if not variants:
            continue
        orig = rankings(text)
        for elem, cond, t, ch in variants:
            mod = rankings(t)
            for m in METHODS:
                raw_rows.append({"qid": qid, "element": elem, "condition": cond,
                                 "method": m, "jaccard": jaccard(orig[m], mod[m])})
            ex_rows.append({"qid": qid, "罪名": crime, "要素": elem, "条件": cond, "改动内容": ch})

    raw = pd.DataFrame(raw_rows)
    raw.to_csv(C.RESULT_DIR / "exp3c_raw.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ex_rows).to_csv(C.RESULT_DIR / "exp3c_examples.csv", index=False, encoding="utf-8-sig")
    month = (raw[raw.element == "日期"].groupby("method")["jaccard"]
             .agg(n="count", mean="mean", std="std").reset_index())
    month.to_csv(C.RESULT_DIR / "exp3c_month_summary.csv", index=False, encoding="utf-8-sig")
    (C.RESULT_DIR / "exp3c_run_meta.json").write_text(json.dumps(
        {"mode": MODE, "query_set": QSET, "n_queries_scanned": len(qids), "top_k": K,
         "rules": {"金额": "first amount x10 vs x1.1", "伤情": "轻伤二级->重伤二级 vs ->轻伤一级",
                   "血液酒精": "all BAC ->60 vs x0.8", "日期": "first YYYY年M月, month+1 (12->11)"}},
        ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n配对数（每个要素、每种条件）：")
    print(raw[raw.method == "bm25"].groupby(["element", "condition"]).size().to_string())
    print("\n改月份对照，前 30 名平均 Jaccard：")
    print(month.to_string(index=False))
    print("\n下一步：python src/exp3c_annotate_helper.py 生成标注表，人工逐行核对后运行 exp3c_recompute.py")


if __name__ == "__main__":
    main()
