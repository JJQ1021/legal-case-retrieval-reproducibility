# -*- coding: utf-8 -*-
"""C3RD 预处理产物的快速体检：相关文书数分布、案由分布、文本长度。"""
import json
from collections import Counter

import config as C

qrels = json.loads(C.QRELS_FILE.read_text(encoding="utf-8"))
queries = json.loads(C.QUERIES_FILE.read_text(encoding="utf-8"))

n_rel = [len(v) for v in qrels.values()]
print(f"相关文书数：最少 {min(n_rel)}，中位数 {sorted(n_rel)[len(n_rel)//2]}，"
      f"最多 {max(n_rel)}，均值 {sum(n_rel)/len(n_rel):.2f}")
print("相关文书数分布（前8）：", Counter(n_rel).most_common(8))

causes = Counter(v.get("crime", "") for v in queries.values())
print(f"\n查询案由 {len(causes)} 种，最常见：", causes.most_common(8))

qlen = [len(v["text"]) for v in queries.values()]
print(f"\n查询长度：中位数 {sorted(qlen)[len(qlen)//2]} 字，最短 {min(qlen)}，最长 {max(qlen)}")

flen, fact_empty = [], 0
with C.CORPUS_FILE.open(encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        flen.append(len(d["fact"]))
        if d["fact"] == d["full"][:2000]:
            fact_empty += 1
flen.sort()
print(f"文书事实段长度：中位数 {flen[len(flen)//2]} 字；回退为全文截断的 {fact_empty} 篇")

# 相关文书与查询是否同案由
same = tot = 0
corpus_cause = {}
with C.CORPUS_FILE.open(encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        corpus_cause[d["doc_id"]] = d.get("cause", "")
for q, rel in qrels.items():
    qc = queries[q].get("crime", "")
    for did in rel:
        tot += 1
        if qc and corpus_cause.get(did) == qc:
            same += 1
print(f"\n相关文书与查询同案由的比例：{same/max(tot,1):.1%}"
      f"（刑事版 LeCaRD 中该比例约 56%，可作对照）")
