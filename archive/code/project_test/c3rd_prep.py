# -*- coding: utf-8 -*-
"""
C3RD（中国民事类案检索数据集）预处理。

数据结构（已核实）：每个查询一个 json 文件（0.json … 1145.json），内含
  q_i          查询编号
  query        查询案情（原告诉称等）
  query_case   查询案件本身的信息（Case、CaseCause、CaseId、JudgeAccusation …）
  <候选字典>   键为 "0"…"99"，值为候选文书，字段同 query_case
  gt_idx       相关候选在候选字典中的下标列表（二元标注，长度约 11–27）

产物与 LeCaRD 流程一致，因此之后可直接复用 build_index / exp1 / exp5。

用法：
  DATASET=c3rd python c3rd_prep.py build              # 默认抽样 300 个查询
  DATASET=c3rd N_QUERIES=1146 python c3rd_prep.py build   # 全量
"""
import json
import os
import random
import re
import sys
from pathlib import Path

from tqdm import tqdm

import config as C

RAW = C.DATA_DIR / "C3RD"
N_QUERIES = int(os.environ.get("N_QUERIES", "300"))   # 抽样查询数，控制语料规模

# 文书正文由这几段拼成；fact 只用事实部分
FACT_KEYS = ["JudgeAccusation"]
FULL_KEYS = ["JudgeAccusation", "JudgeReason", "JudgeResult"]


def clean(t):
    return re.sub(r"\s+", "", str(t or ""))


def find_dir():
    if (RAW / "0.json").exists():
        return RAW
    for p in sorted(RAW.rglob("0.json")):
        return p.parent
    return None


def split_obj(obj):
    """返回 (查询文本, 查询案由, 候选字典, gt 下标列表)。"""
    query = clean(obj.get("query"))
    qcase = obj.get("query_case") or {}
    cause = "、".join(qcase.get("CaseCause") or []) if isinstance(qcase.get("CaseCause"), list) \
        else str(qcase.get("CaseCause") or "")
    cands, gt = None, None
    for k, v in obj.items():
        if k in ("q_i", "query", "query_case"):
            continue
        if isinstance(v, dict) and v and all(isinstance(x, dict) for x in list(v.values())[:3]):
            cands = v
        elif isinstance(v, list) and v and all(isinstance(x, int) for x in v[:5]):
            gt = v
    return query, cause, cands, gt


def doc_text(d):
    full = "".join(clean(d.get(k)) for k in FULL_KEYS)
    fact = "".join(clean(d.get(k)) for k in FACT_KEYS)
    return full, (fact if len(fact) > 100 else full[:2000])


def main():
    random.seed(C.RANDOM_SEED)
    d = find_dir()
    if d is None:
        raise SystemExit(f"未在 {RAW} 下找到 0.json，请检查解压位置")
    files = sorted(d.glob("*.json"), key=lambda p: int(p.stem) if p.stem.isdigit() else 1 << 30)
    print(f"查询文件 {len(files)} 个，目录 {d}")

    if C.DEBUG:
        files = files[:C.DEBUG_N_QUERIES]
    elif N_QUERIES < len(files):
        files = sorted(random.sample(files, N_QUERIES),
                       key=lambda p: int(p.stem) if p.stem.isdigit() else 0)
        print(f"随机抽样 {len(files)} 个查询（可用环境变量 N_QUERIES 调整）")

    queries, qrels, corpus, cand_of_q = {}, {}, {}, {}
    n_bad = n_short = 0
    for f in tqdm(files, desc="读取查询与候选"):
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            n_bad += 1
            continue
        qid = str(obj.get("q_i", f.stem))
        query, cause, cands, gt = split_obj(obj)
        if not query or not cands:
            n_bad += 1
            continue

        idx2docid, ids = {}, []
        for k, v in cands.items():
            did = str(v.get("CaseId") or f"{qid}_{k}")
            idx2docid[str(k)] = did
            ids.append(did)
            if did in corpus:
                continue
            full, fact = doc_text(v)
            if len(full) < 200:
                n_short += 1
                continue
            cc = v.get("CaseCause")
            corpus[did] = {
                "doc_id": did,
                "title": str(v.get("Case") or ""),
                "cause": "、".join(cc) if isinstance(cc, list) else str(cc or ""),
                "full": full,
                "fact": fact,
            }

        rel = {}
        for i in (gt or []):
            did = idx2docid.get(str(i))
            if did and did in corpus:
                rel[did] = 3            # 二元标注，统一记为最高等级
        if not rel:
            n_bad += 1
            continue
        queries[qid] = {"text": query, "crime": cause}   # 沿用 crime 字段名存案由
        qrels[qid] = rel
        cand_of_q[qid] = ids

    print(f"有效查询 {len(queries)} 个；统一文书库 {len(corpus)} 篇；"
          f"跳过查询 {n_bad} 个，过短文书 {n_short} 篇")
    print(f"平均每查询相关文书 {sum(len(v) for v in qrels.values()) / max(len(qrels), 1):.1f} 篇")

    # 切块
    n = 0
    with C.CHUNK_FILE.open("w", encoding="utf-8") as fo:
        for doc in tqdm(corpus.values(), desc="切块"):
            for mode in C.FIELD_MODES:
                t, i, j = doc[mode], 0, 0
                while i < len(t) and j < C.MAX_CHUNKS_PER_DOC:
                    fo.write(json.dumps({"chunk_id": f"{doc['doc_id']}__{mode}__{j}",
                                         "doc_id": doc["doc_id"], "mode": mode,
                                         "text": t[i:i + C.CHUNK_SIZE]},
                                        ensure_ascii=False) + "\n")
                    i += C.CHUNK_SIZE - C.CHUNK_OVERLAP
                    j += 1
                    n += 1
    print(f"文本块 {n} 个（字段模式：{C.FIELD_MODES}）")

    qids = sorted(queries)
    shuffled = qids[:]
    random.shuffle(shuffled)
    n_dev = max(1, int(len(shuffled) * C.DEV_RATIO))
    split = {"dev": sorted(shuffled[:n_dev]), "test": sorted(shuffled[n_dev:])}

    with C.CORPUS_FILE.open("w", encoding="utf-8") as fo:
        for doc in corpus.values():
            fo.write(json.dumps(doc, ensure_ascii=False) + "\n")
    C.QUERIES_FILE.write_text(json.dumps(
        {q: {**queries[q], "candidates": cand_of_q[q]} for q in qids},
        ensure_ascii=False, indent=2), encoding="utf-8")
    C.QRELS_FILE.write_text(json.dumps(qrels, ensure_ascii=False, indent=2), encoding="utf-8")
    C.SPLIT_FILE.write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"dev {len(split['dev'])}，test {len(split['test'])}；产物写入 {C.WORK_DIR}")
    print("提示：C3RD 为二元标注，config.REL_THRESHOLD 保持默认即可（本脚本统一写作等级 3）")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd != "build":
        raise SystemExit("结构已核实，只需运行：DATASET=c3rd python c3rd_prep.py build")
    main()
