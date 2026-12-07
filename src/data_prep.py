# -*- coding: utf-8 -*-
"""
预处理。三件事：
1. 把所有查询的候选文书合并成一个统一文书库（关键设定，见下方说明）
2. 抽取"基本案情"字段，供 fact 模式检索
3. 长文书切块；划分 dev / test 查询

关于统一文书库：LeCaRD 原始设定是每个查询在自己的约 100 篇候选内排序，
但法官实际是在整个案例库里检索。合并后每个查询要在全库（数千至上万篇）中
检索，"遗漏"才有现实含义。原始设定的结果在 exp1 中作为对照一并输出。
"""
import json
import random
import re
from pathlib import Path

from tqdm import tqdm

import config as C


# ---------------------------------------------------------------- 读取原始数据
def load_queries():
    """返回 {qid: {"text": 案情描述, "crime": 罪名}}"""
    text = C.QUERY_FILE.read_text(encoding="utf-8").strip()
    rows = []
    try:
        obj = json.loads(text)
        rows = obj if isinstance(obj, list) else list(obj.values())
    except json.JSONDecodeError:
        rows = [json.loads(l) for l in text.split("\n") if l.strip()]

    queries = {}
    for r in rows:
        # TODO-核对：字段名按 inspect_data.py 的输出调整
        qid = str(r.get("ridx", r.get("qid", r.get("id"))))
        qtext = r.get("q", r.get("query", r.get("fact", "")))
        crime = r.get("crime", r.get("charge", ""))
        if isinstance(crime, list):
            crime = "、".join(crime)
        if qid and qtext:
            queries[qid] = {"text": str(qtext).strip(), "crime": str(crime)}
    return queries


def load_qrels():
    """返回 {qid: {doc_id: 相关性等级(int)}}"""
    obj = json.loads(C.LABEL_FILE.read_text(encoding="utf-8"))
    qrels = {}
    for qid, d in obj.items():
        if isinstance(d, dict):
            qrels[str(qid)] = {str(k): int(v) for k, v in d.items()}
        else:
            raise ValueError("Expected graded dict labels; do not convert ungraded lists to grade 3")
    return qrels


# ---------------------------------------------------------------- 文书字段处理
# 裁判文书中"基本案情"部分的常见起止标志
FACT_START = re.compile(
    r"(经审理查明|公诉机关指控|检察院指控|审理查明|原审判决认定|本院查明|指控[，,：:])"
)
FACT_END = re.compile(
    r"(本院认为|上述事实，有|上述事实有|以上事实，有|经查[，,]|综上)"
)


def extract_fact(full_text: str) -> str:
    """抽取基本案情部分。抽不到就退回全文前 2000 字，并在统计中记一笔。"""
    m1 = FACT_START.search(full_text)
    if not m1:
        return full_text[:2000]
    start = m1.start()
    m2 = FACT_END.search(full_text, m1.end())
    end = m2.start() if m2 else min(len(full_text), start + 4000)
    seg = full_text[start:end].strip()
    return seg if len(seg) > 100 else full_text[:2000]


def clean(text: str) -> str:
    text = re.sub(r"\s+", "", text)      # 裁判文书里换行和空格没有语义
    return text


def chunk_text(text: str, size: int, overlap: int, max_chunks: int):
    chunks, i = [], 0
    while i < len(text) and len(chunks) < max_chunks:
        chunks.append(text[i:i + size])
        i += size - overlap
    return chunks


# ---------------------------------------------------------------- 主流程
def main():
    random.seed(C.RANDOM_SEED)

    queries = load_queries()
    qrels = load_qrels()
    qids = sorted(set(queries) & set(qrels))
    missing_candidates = [q for q in qids if not list((C.CANDIDATE_DIR / q).glob("*.json"))]
    qids = [q for q in qids if q not in missing_candidates]
    if not qids:
        raise ValueError("No usable queries: check data paths and candidate layout")
    if C.DEBUG:
        qids = qids[:C.DEBUG_N_QUERIES]
    print(f"有效查询 {len(qids)} 个")

    # --- 合并候选文书，去重 ---
    corpus, cand_of_query, n_fact_fail = {}, {}, 0
    for qid in tqdm(qids, desc="读取候选文书"):
        sub = C.CANDIDATE_DIR / qid
        if not sub.exists():
            cand_of_query[qid] = []
            continue
        ids = []
        for f in sorted(sub.glob("*.json")):
            doc_id = f.stem
            ids.append(doc_id)
            if doc_id in corpus:
                continue
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(d, list):
                d = d[0]
            # TODO-核对：正文字段名，常见为 qw / ajjbqk / content / fullText
            full = d.get("qw") or d.get("content") or d.get("fullText") or ""
            full = clean(str(full))
            if len(full) < 200:
                continue
            fact = extract_fact(full)
            if fact == full[:2000]:
                n_fact_fail += 1
            corpus[doc_id] = {
                "doc_id": doc_id,
                "title": str(d.get("ajName", d.get("title", ""))),
                "full": full,
                "fact": fact,
            }
        cand_of_query[qid] = [d for d in ids if d in corpus]

    print(f"统一文书库共 {len(corpus)} 篇；"
          f"基本案情抽取失败 {n_fact_fail} 篇（{n_fact_fail / max(len(corpus),1):.1%}，需在论文中报告）")

    # Remove queries without retained candidate texts before splitting.
    excluded_empty = [q for q in qids if not cand_of_query[q]]
    qids = [q for q in qids if q not in excluded_empty]
    if len(qids) < 2:
        raise ValueError("Need at least two usable queries")
    (C.WORK_DIR / "preprocessing_audit.json").write_text(json.dumps({
        "missing_candidate_queries": missing_candidates,
        "empty_after_filter": excluded_empty, "n_queries": len(qids),
        "n_corpus": len(corpus), "fact_fallback_count": n_fact_fail,
        "seed": C.RANDOM_SEED}, indent=2))

    # --- 切块 ---
    with C.CHUNK_FILE.open("w", encoding="utf-8") as fo:
        n_chunk = 0
        for doc in tqdm(corpus.values(), desc="切块"):
            for mode in C.FIELD_MODES:
                for j, ck in enumerate(chunk_text(doc[mode], C.CHUNK_SIZE,
                                                  C.CHUNK_OVERLAP, C.MAX_CHUNKS_PER_DOC)):
                    fo.write(json.dumps({
                        "chunk_id": f"{doc['doc_id']}__{mode}__{j}",
                        "doc_id": doc["doc_id"],
                        "mode": mode,
                        "text": ck,
                    }, ensure_ascii=False) + "\n")
                    n_chunk += 1
    print(f"共 {n_chunk} 个文本块")

    # --- 划分 dev / test（alpha 只在 dev 上选）---
    shuffled = qids[:]
    random.shuffle(shuffled)
    n_dev = max(1, int(len(shuffled) * C.DEV_RATIO))
    split = {"dev": sorted(shuffled[:n_dev]), "test": sorted(shuffled[n_dev:])}
    print(f"dev {len(split['dev'])} 个查询，test {len(split['test'])} 个查询")

    # --- 落盘 ---
    with C.CORPUS_FILE.open("w", encoding="utf-8") as fo:
        for doc in corpus.values():
            fo.write(json.dumps(doc, ensure_ascii=False) + "\n")
    C.QUERIES_FILE.write_text(json.dumps(
        {q: {**queries[q], "candidates": cand_of_query[q]} for q in qids},
        ensure_ascii=False, indent=2), encoding="utf-8")
    C.QRELS_FILE.write_text(json.dumps(
        {q: qrels[q] for q in qids}, ensure_ascii=False, indent=2), encoding="utf-8")
    C.SPLIT_FILE.write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")
    print("预处理完成，产物在 work/")


if __name__ == "__main__":
    main()
