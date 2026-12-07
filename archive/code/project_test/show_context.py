# -*- coding: utf-8 -*-
"""打印需要看案情确认的 19 个查询中，被改动要素前后的原文，供标注复核。"""
import json
import re

import config as C

NEED = ['0', '11', '1355', '15', '1978', '2', '2143', '221', '29', '3805',
        '3814', '3817', '4719', '4738', '5', '5223', '706', '8', '9']

queries = json.loads(C.QUERIES_FILE.read_text(encoding="utf-8"))
AMT = re.compile(r"(?<![\d,\.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*(万元|元)")
INJ = re.compile(r"(轻微伤|轻伤[一二]级|重伤[一二]级)")


def around(text, m, w=90):
    s, e = m.start(), m.end()
    return text[max(0, s - w):s] + "【" + text[s:e] + "】" + text[e:e + w]


for q in NEED:
    item = queries.get(q)
    if not item:
        print(f"\n### {q}：未找到")
        continue
    t = item["text"]
    print(f"\n### qid={q}  罪名={item.get('crime','')}  全文{len(t)}字")
    hits = [("金额", m) for m in AMT.finditer(t) if float(m.group(1).replace(",", "") + (m.group(2) or "")) >= 100][:1]
    hits += [("伤情", m) for m in INJ.finditer(t)][:1]
    if not hits:
        print("  （未匹配到金额或伤情，以下为案情前300字）")
        print("  " + t[:300])
    for kind, m in hits:
        print(f"  [{kind}] {around(t, m)}")
