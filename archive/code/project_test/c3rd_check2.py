# -*- coding: utf-8 -*-
"""
判断 C3RD 的相关性标注是否等同于"同案由"。

对每个查询，在其 100 篇候选中统计：
  A = 与查询同案由的候选数
  B = 标为相关（gt）的候选数
  A∩B、A\B（同案由但未标相关）、B\A（标相关但不同案由）
若 A 与 B 几乎完全重合，说明标注由案由派生，而非独立的相似性判断。
"""
import json
from collections import Counter

import config as C

queries = json.loads(C.QUERIES_FILE.read_text(encoding="utf-8"))
qrels = json.loads(C.QRELS_FILE.read_text(encoding="utf-8"))
cause = {}
with C.CORPUS_FILE.open(encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        cause[d["doc_id"]] = d.get("cause", "")

rows, exact = [], 0
same_not_rel_total = rel_not_same_total = 0
for q, v in queries.items():
    qc = v.get("crime", "")
    cands = [d for d in v["candidates"] if d in cause]
    same = {d for d in cands if cause[d] == qc}
    rel = set(qrels.get(q, {}))
    a_b, b_a = same - rel, rel - same
    same_not_rel_total += len(a_b)
    rel_not_same_total += len(b_a)
    if not a_b and not b_a:
        exact += 1
    rows.append((q, len(cands), len(same), len(rel), len(a_b), len(b_a)))

n = len(rows)
print(f"查询数 {n}")
print(f"「同案由集合」与「相关集合」完全一致的查询：{exact} / {n}（{exact/n:.1%}）")
print(f"同案由但未标为相关的候选，合计 {same_not_rel_total} 篇")
print(f"标为相关但不同案由的候选，合计 {rel_not_same_total} 篇")
print("\n每查询：候选数 / 同案由数 / 相关数 —— 前 10 个")
for r in rows[:10]:
    print(f"  {r[0]:>5}  候选{r[1]:3d}  同案由{r[2]:3d}  相关{r[3]:3d}  "
          f"同案由未标相关{r[4]:3d}  相关非同案由{r[5]:3d}")

diff = Counter(r[2] - r[3] for r in rows)
print("\n(同案由数 − 相关数) 的分布：", diff.most_common(8))

# 候选池里同案由文书的占比，判断池子本身是否按案由构造
ratio = [r[2] / max(r[1], 1) for r in rows]
ratio.sort()
print(f"\n候选池中同案由文书占比：中位数 {ratio[len(ratio)//2]:.1%}，"
      f"最低 {ratio[0]:.1%}，最高 {ratio[-1]:.1%}")

# 全库范围内同案由文书有多少（决定全库检索的难度）
allc = Counter(cause.values())
tot = [allc.get(queries[q].get("crime", ""), 0) for q in queries]
tot.sort()
print(f"全库中与查询同案由的文书数：中位数 {tot[len(tot)//2]}，"
      f"最少 {tot[0]}，最多 {tot[-1]}（库共 {len(cause)} 篇）")
