# -*- coding: utf-8 -*-
"""
实验五：导出"被一种方法检出、被另一种方法遗漏"的高相关案例，供人工归因。

产出 results/exp5_cases_to_annotate.xlsx，两个工作表：
  dense遗漏  BM25 检出而语义检索遗漏的案例
  bm25遗漏   语义检索检出而 BM25 遗漏的案例

建议与有刑事审判或辩护经验的人共同标注，并报告标注一致性（Cohen's kappa）。
"""
import json
import random

import pandas as pd

import config as C
from search_runner import load_all

MODE = "fact"
CUT = 30            # 以前 30 篇为界定义"检出"
N_PER_SIDE = 50

REASON_OPTIONS = (
    "1=关键情节表述不同；2=数额/数量决定相关性；3=罪名相同但行为模式不同；"
    "4=法条引用差异；5=文书长度或结构导致；6=标注本身存疑；7=其他"
)


def main():
    queries, qrels, split = load_all()
    runs = json.loads((C.WORK_DIR / f"runs_{MODE}.json").read_text(encoding="utf-8"))
    corpus = {}
    with C.CORPUS_FILE.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            corpus[d["doc_id"]] = d

    miss_dense, miss_bm25 = [], []
    for qid in split["test"]:
        if qid not in runs:
            continue
        rel = {d for d, v in qrels.get(qid, {}).items() if v >= C.REL_THRESHOLD}
        top_d = set(runs[qid]["dense"][:CUT])
        top_b = set(runs[qid]["bm25"][:CUT])
        for doc_id in rel & top_b - top_d:
            miss_dense.append((qid, doc_id))
        for doc_id in rel & top_d - top_b:
            miss_bm25.append((qid, doc_id))

    rng = random.Random(C.RANDOM_SEED)
    rng.shuffle(miss_dense)
    rng.shuffle(miss_bm25)

    def build(pairs, label):
        rows = []
        for qid, doc_id in pairs[:N_PER_SIDE]:
            doc = corpus.get(doc_id, {})
            rows.append({
                "遗漏方": label,
                "qid": qid,
                "查询案情": queries[qid]["text"][:400],
                "被遗漏文书编号": doc_id,
                "文书标题": doc.get("title", ""),
                "文书案情片段": doc.get("fact", "")[:600],
                "相关性等级": qrels[qid].get(doc_id, ""),
                f"遗漏原因（{REASON_OPTIONS}）": "",
                "该案例对裁判是否重要(1重要/0一般)": "",
                "标注人": "",
            })
        return pd.DataFrame(rows)

    out = C.RESULT_DIR / "exp5_cases_to_annotate.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        build(miss_dense, "语义检索遗漏").to_excel(w, sheet_name="dense遗漏", index=False)
        build(miss_bm25, "关键词检索遗漏").to_excel(w, sheet_name="bm25遗漏", index=False)

    print(f"语义检索遗漏 {len(miss_dense)} 例，关键词检索遗漏 {len(miss_bm25)} 例")
    print(f"已导出待标注表格：{out}")


if __name__ == "__main__":
    main()
