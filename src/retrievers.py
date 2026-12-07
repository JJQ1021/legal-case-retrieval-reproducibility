# -*- coding: utf-8 -*-
"""
检索器。四种基础方法 + 两种融合：
  bm25    关键词检索（jieba 分词 + 法律词典）
  dense   BGE-M3 稠密向量，对应"智能语义检索"
  sparse  BGE-M3 学习型稀疏权重
  fusion  min-max 归一化后加权融合（alpha 在 dev 上选）
  rrf     倒数排名融合，无需调参

文书级得分统一用 MaxP：取该文书所有文本块中的最高分。
"""
import math
import pickle
from collections import defaultdict

import jieba
import numpy as np

import config as C

# ---------------------------------------------------------------- 分词
LEGAL_WORDS = [
    "入户抢劫", "持械", "数额巨大", "数额特别巨大", "数额较大", "轻伤一级", "轻伤二级",
    "重伤一级", "重伤二级", "累犯", "自首", "立功", "坦白", "从犯", "主犯", "既遂", "未遂",
    "缓刑", "假释", "取保候审", "认罪认罚", "犯罪中止", "犯罪预备", "共同犯罪",
    "盗窃罪", "抢劫罪", "诈骗罪", "故意伤害罪", "交通肇事罪", "危险驾驶罪",
    "走私、贩卖、运输、制造毒品罪", "非法吸收公众存款罪", "职务侵占罪",
]
for w in LEGAL_WORDS:
    jieba.add_word(w)

STOPWORDS = set("的 了 和 与 及 在 是 有 被 对 就 都 而 及其 等 之 以 其 该 本 该案 中 上 下".split())


def tokenize(text: str):
    return [t for t in jieba.lcut(text) if t.strip() and t not in STOPWORDS]


# ---------------------------------------------------------------- BM25
class BM25Index:
    """自实现 BM25，倒排索引存 numpy 数组，比 rank_bm25 省内存。"""

    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.inverted = {}      # term -> (chunk_idx array, tf array)
        self.doc_len = None
        self.avgdl = 0.0
        self.N = 0
        self.idf = {}

    def build(self, texts):
        self.N = len(texts)
        tmp = defaultdict(list)
        doc_len = np.zeros(self.N, dtype=np.float32)
        for i, t in enumerate(texts):
            toks = tokenize(t)
            doc_len[i] = len(toks)
            tf = defaultdict(int)
            for tok in toks:
                tf[tok] += 1
            for tok, c in tf.items():
                tmp[tok].append((i, c))
        self.doc_len = doc_len
        self.avgdl = float(doc_len.mean()) if self.N else 1.0
        for tok, lst in tmp.items():
            idxs = np.array([x[0] for x in lst], dtype=np.int32)
            tfs = np.array([x[1] for x in lst], dtype=np.float32)
            self.inverted[tok] = (idxs, tfs)
            df = len(lst)
            self.idf[tok] = math.log(1 + (self.N - df + 0.5) / (df + 0.5))
        return self

    def search(self, query: str):
        """返回 {chunk_idx: score}，只算有词命中的块。"""
        scores = defaultdict(float)
        for tok in set(tokenize(query)):
            if tok not in self.inverted:
                continue
            idxs, tfs = self.inverted[tok]
            dl = self.doc_len[idxs]
            denom = tfs + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            s = self.idf[tok] * tfs * (self.k1 + 1) / denom
            for i, v in zip(idxs, s):
                scores[int(i)] += float(v)
        return scores


# ---------------------------------------------------------------- BGE-M3
class M3Index:
    """稠密向量矩阵 + 稀疏权重倒排索引。"""

    def __init__(self, dense_emb=None, sparse_inverted=None):
        self.dense_emb = dense_emb                 # (n_chunk, dim) float16, 已 L2 归一化
        self.sparse_inverted = sparse_inverted     # token_id -> (idx array, weight array)

    def search_dense(self, q_vec):
        sims = self.dense_emb.astype(np.float32) @ q_vec.astype(np.float32)
        return sims                                # 返回全量数组

    def search_sparse(self, q_weights: dict):
        scores = defaultdict(float)
        for tid, qw in q_weights.items():
            entry = self.sparse_inverted.get(tid)
            if entry is None:
                continue
            idxs, ws = entry
            for i, w in zip(idxs, ws):
                scores[int(i)] += float(qw) * float(w)
        return scores


# ---------------------------------------------------------------- 聚合与融合
def chunk_to_doc(chunk_scores, chunk_doc_ids, topn=None):
    """MaxP：文书得分 = 其所有块的最高分。chunk_scores 可以是 dict 或全量数组。"""
    doc = {}
    if isinstance(chunk_scores, dict):
        it = chunk_scores.items()
    else:
        nz = np.nonzero(chunk_scores)[0] if len(chunk_scores) > 200000 else range(len(chunk_scores))
        it = ((int(i), float(chunk_scores[i])) for i in nz)
    for i, s in it:
        d = chunk_doc_ids[i]
        if s > doc.get(d, -1e9):
            doc[d] = s
    if topn:
        doc = dict(sorted(doc.items(), key=lambda x: (-x[1], str(x[0])))[:topn])
    return doc


def minmax(d: dict):
    if not d:
        return {}
    vs = np.array(list(d.values()), dtype=np.float32)
    lo, hi = float(vs.min()), float(vs.max())
    if hi - lo < 1e-9:
        return {k: 1.0 for k in d}
    return {k: (v - lo) / (hi - lo) for k, v in d.items()}


def fuse_score(dense_doc: dict, sparse_doc: dict, alpha: float):
    """并集 + 分数融合。对方缺失的候选按 0 分处理（归一化后的最低分）。"""
    dn, sn = minmax(dense_doc), minmax(sparse_doc)
    keys = sorted(set(dn) | set(sn))
    return {k: alpha * dn.get(k, 0.0) + (1 - alpha) * sn.get(k, 0.0) for k in keys}


def fuse_rrf(*score_dicts, k=C.RRF_K):
    out = defaultdict(float)
    for d in score_dicts:
        for rank, (doc_id, _) in enumerate(sorted(d.items(), key=lambda x: (-x[1], str(x[0]))), start=1):
            out[doc_id] += 1.0 / (k + rank)
    return dict(out)


def topk(d: dict, k: int):
    return [doc_id for doc_id, _ in sorted(d.items(), key=lambda x: (-x[1], str(x[0])))[:k]]


# ---------------------------------------------------------------- 持久化
def save_pickle(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=4)


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)
