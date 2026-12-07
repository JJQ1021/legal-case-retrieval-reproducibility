# -*- coding: utf-8 -*-
"""
检索执行的公共模块。各实验脚本都从这里取检索结果，保证方法实现完全一致。
"""
import json
from functools import lru_cache

import numpy as np

import config as C
from retrievers import (M3Index, chunk_to_doc, fuse_rrf, fuse_score, load_pickle,
                        topk)


@lru_cache(maxsize=4)
def load_mode(mode):
    """加载某个字段模式下的全部索引。用 lru_cache 避免重复读盘。"""
    meta = json.loads((C.WORK_DIR / f"chunkmeta_{mode}.json").read_text(encoding="utf-8"))
    bm25 = load_pickle(C.WORK_DIR / f"bm25_{mode}.pkl")
    dense = np.load(C.WORK_DIR / f"dense_{mode}.npy")
    sparse_inv = load_pickle(C.WORK_DIR / f"sparse_{mode}.pkl")
    return {
        "doc_ids": meta["doc_ids"],
        "bm25": bm25,
        "m3": M3Index(dense, sparse_inv),
    }


@lru_cache(maxsize=1)
def load_m3_model():
    from FlagEmbedding import BGEM3FlagModel
    return BGEM3FlagModel(C.BGE_M3_PATH, use_fp16=C.USE_FP16)


def encode_query(text):
    out = load_m3_model().encode([text], return_dense=True, return_sparse=True,
                                 return_colbert_vecs=False)
    vec = np.asarray(out["dense_vecs"][0], dtype=np.float32)
    vec /= (np.linalg.norm(vec) + 1e-9)
    weights = {str(k): float(v) for k, v in out["lexical_weights"][0].items()}
    return vec, weights


def base_scores(query_text, mode, restrict_docs=None):
    """
    返回三种基础方法的文书级得分 dict。
    restrict_docs 不为 None 时只保留这些文书（用于复现 LeCaRD 原始的候选内排序设定）。
    """
    idx = load_mode(mode)
    doc_ids = idx["doc_ids"]
    qvec, qw = encode_query(query_text)

    bm25_doc = chunk_to_doc(idx["bm25"].search(query_text), doc_ids)
    dense_doc = chunk_to_doc(idx["m3"].search_dense(qvec), doc_ids)
    sparse_doc = chunk_to_doc(idx["m3"].search_sparse(qw), doc_ids)

    if restrict_docs is not None:
        keep = set(restrict_docs)
        bm25_doc = {k: v for k, v in bm25_doc.items() if k in keep}
        dense_doc = {k: v for k, v in dense_doc.items() if k in keep}
        sparse_doc = {k: v for k, v in sparse_doc.items() if k in keep}
    return bm25_doc, dense_doc, sparse_doc


def all_methods(query_text, mode, alpha, restrict_docs=None, k=None):
    """返回 {方法名: [doc_id 排序]}"""
    k = k or C.TOPK_RETURN
    bm25_doc, dense_doc, sparse_doc = base_scores(query_text, mode, restrict_docs)
    fusion = fuse_score(dense_doc, sparse_doc, alpha)
    rrf = fuse_rrf(dense_doc, sparse_doc)
    rrf_bm = fuse_rrf(dense_doc, bm25_doc)
    return {
        "bm25": topk(bm25_doc, k),
        "dense": topk(dense_doc, k),
        "sparse": topk(sparse_doc, k),
        f"fusion(a={alpha})": topk(fusion, k),
        "rrf(dense+sparse)": topk(rrf, k),
        "rrf(dense+bm25)": topk(rrf_bm, k),
    }


def load_all():
    queries = json.loads(C.QUERIES_FILE.read_text(encoding="utf-8"))
    qrels = json.loads(C.QRELS_FILE.read_text(encoding="utf-8"))
    split = json.loads(C.SPLIT_FILE.read_text(encoding="utf-8"))
    return queries, qrels, split
