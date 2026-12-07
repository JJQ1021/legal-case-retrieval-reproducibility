# -*- coding: utf-8 -*-
"""
建索引。对每种检索字段模式（full / fact）分别建：
  - BM25 倒排索引
  - BGE-M3 稠密向量矩阵
  - BGE-M3 稀疏权重倒排索引

耗时主要在 BGE-M3 编码。4090 上约 10 万块需 30–60 分钟，中途可断点续跑
（已编码的块会缓存在 work/dense_<mode>.npy）。
"""
import json

import numpy as np
from tqdm import tqdm

import config as C
from retrievers import BM25Index, save_pickle


def load_chunks(mode):
    ids, texts, doc_ids = [], [], []
    with C.CHUNK_FILE.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["mode"] != mode:
                continue
            ids.append(r["chunk_id"])
            texts.append(r["text"])
            doc_ids.append(r["doc_id"])
    return ids, texts, doc_ids


def build_bm25(mode, texts):
    out = C.WORK_DIR / f"bm25_{mode}.pkl"
    if out.exists():
        print(f"[{mode}] BM25 索引已存在，跳过")
        return
    print(f"[{mode}] 构建 BM25 索引，{len(texts)} 块")
    save_pickle(BM25Index().build(texts), out)


def build_m3(mode, texts):
    dense_out = C.WORK_DIR / f"dense_{mode}.npy"
    sparse_out = C.WORK_DIR / f"sparse_{mode}.pkl"
    if dense_out.exists() and sparse_out.exists():
        print(f"[{mode}] BGE-M3 索引已存在，跳过")
        return

    from FlagEmbedding import BGEM3FlagModel
    model = BGEM3FlagModel(C.BGE_M3_PATH, use_fp16=C.USE_FP16)

    dense_list, sparse_list = [], []
    bs = C.ENCODE_BATCH_SIZE
    for i in tqdm(range(0, len(texts), bs), desc=f"[{mode}] 编码"):
        out = model.encode(texts[i:i + bs],
                           batch_size=bs,
                           max_length=C.CHUNK_SIZE + 64,
                           return_dense=True,
                           return_sparse=True,
                           return_colbert_vecs=False)
        dense_list.append(np.asarray(out["dense_vecs"], dtype=np.float16))
        sparse_list.extend(out["lexical_weights"])

    dense = np.concatenate(dense_list, axis=0)
    dense /= (np.linalg.norm(dense.astype(np.float32), axis=1, keepdims=True) + 1e-9)
    np.save(dense_out, dense.astype(np.float16))
    print(f"[{mode}] 稠密矩阵 {dense.shape} 已保存")

    # 稀疏权重转倒排索引
    inv = {}
    tmp = {}
    for idx, w in enumerate(sparse_list):
        for tid, val in w.items():
            tmp.setdefault(str(tid), []).append((idx, float(val)))
    for tid, lst in tmp.items():
        inv[tid] = (np.array([x[0] for x in lst], dtype=np.int32),
                    np.array([x[1] for x in lst], dtype=np.float32))
    save_pickle(inv, sparse_out)
    print(f"[{mode}] 稀疏倒排索引 {len(inv)} 个 token 已保存")


def main():
    for mode in C.FIELD_MODES:
        ids, texts, doc_ids = load_chunks(mode)
        if not texts:
            print(f"[{mode}] 无数据，跳过")
            continue
        (C.WORK_DIR / f"chunkmeta_{mode}.json").write_text(
            json.dumps({"chunk_ids": ids, "doc_ids": doc_ids}, ensure_ascii=False),
            encoding="utf-8")
        build_bm25(mode, texts)
        build_m3(mode, texts)
    print("索引构建完成")


if __name__ == "__main__":
    main()
