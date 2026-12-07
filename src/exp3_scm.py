# -*- coding: utf-8 -*-
"""
民事版实验三：以 CAIL2019-SCM（民间借贷）的利率区间做配对扰动。

思路与刑事版一致，但利率区间是现成的法律界限，无需逐条核对数额标准：
  按《最高人民法院关于审理民间借贷案件适用法律若干问题的规定》（2015年）
  年利率 24% 以内受保护，24% 至 36% 为自然债务区间，超过 36% 的部分无效。
  数据集案件均为 2019 年以前，适用上述标准；2020 年修正后改为 LPR 四倍，
  论文中需说明这一时点问题。

配对设计（两种改动的文字改动量相同，只有法律意义不同）：
  设案件年利率为 r，最近的上方界限为 T，取 d = T − r + 0.5
  跨档改动：r + d（刚越过界限，进入不同的效力区间）
  同档改动：r − d（同等幅度，仍留在原区间）

语料库由数据集中全部案件文本去重构成，查询为含明确年利率的案件事实。
本实验只测量"检索结果是否随改动而变化"，不需要相关性标注。

用法：
  DATASET=scm python exp3_scm.py build     # 建语料库与索引
  DATASET=scm python exp3_scm.py run       # 扰动与统计
"""
import json
import re
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

import config as C
from evaluate import bootstrap_ci, paired_randomization_test
from retrievers import BM25Index, chunk_to_doc, fuse_rrf, load_pickle, save_pickle, topk

RAW = C.DATA_DIR / "CAIL2019-SCM"     # 解压后的目录，内含 *.json
CORPUS = C.WORK_DIR / "scm_corpus.jsonl"
BM25_F = C.WORK_DIR / "scm_bm25.pkl"
DENSE_F = C.WORK_DIR / "scm_dense.npy"
META_F = C.WORK_DIR / "scm_meta.json"
MAXLEN = 1500          # 每篇取前 1500 字参与检索
K = 30
N_QUERY = 200          # 最多抽多少个含利率的案件做查询
THRESHOLDS = [24.0, 36.0]


# ---------------------------------------------------------------- 利率识别
# 年利率的常见写法：年利率24%、年息24%、按年利率百分之二十四
RATE = re.compile(r"(?:年利率|年息|年化利率)[约为是]?\s*(\d{1,3}(?:\.\d+)?)\s*%")
# 月利率：月利率2%（= 年 24%）、月息2分
RATE_M = re.compile(r"(?:月利率|月息)[约为是]?\s*(\d{1,2}(?:\.\d+)?)\s*%")


def find_rate(text):
    """返回 (原文片段, 年化利率, 是否月利率)。"""
    m = RATE.search(text)
    if m:
        return m.group(0), float(m.group(1)), False
    m = RATE_M.search(text)
    if m:
        return m.group(0), float(m.group(1)) * 12, True
    return None, None, None


def fmt(x):
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else f"{x:.1f}"


def make_pair(text):
    """返回 ((跨档文本, 说明), (同档文本, 说明))，无法构造则返回 None。"""
    raw, annual, is_month = find_rate(text)
    if raw is None:
        return None
    up = [t for t in THRESHOLDS if t > annual]
    if not up:
        return None                      # 已超过 36%，无上方界限
    T = min(up)
    d = T - annual + 0.5
    cross, same = annual + d, annual - d
    if same <= 0.5:
        return None                      # 同档改动会降到近乎无息，剔除
    lo = min([t for t in THRESHOLDS if t < annual], default=0.0)
    if same < lo:
        return None                      # 同档改动会向下跨档，剔除
    div = 12 if is_month else 1
    new_raw = lambda v: re.sub(r"\d{1,3}(?:\.\d+)?", fmt(v / div), raw, count=1)
    return ((text.replace(raw, new_raw(cross)),
             f"{raw} -> {new_raw(cross)}（年化 {fmt(annual)}% → {fmt(cross)}%，越过 {fmt(T)}%）"),
            (text.replace(raw, new_raw(same)),
             f"{raw} -> {new_raw(same)}（年化 {fmt(annual)}% → {fmt(same)}%，同一区间）"))


# ---------------------------------------------------------------- 语料库与索引
def load_texts():
    texts = {}
    for f in sorted(RAW.rglob("*.json*")):
        raw = f.read_text(encoding="utf-8", errors="ignore")
        rows = []
        try:
            obj = json.loads(raw)
            rows = obj if isinstance(obj, list) else [obj]
        except json.JSONDecodeError:
            for line in raw.split("\n"):
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
        for r in rows:
            if not isinstance(r, dict):
                continue
            for k in ("A", "B", "C"):
                t = re.sub(r"\s+", "", str(r.get(k, "")))
                if len(t) > 200:
                    texts[str(abs(hash(t)) % (10 ** 12))] = t[:MAXLEN]
    return texts


def build():
    texts = load_texts()
    print(f"去重后案件文本 {len(texts)} 篇")
    if not texts:
        raise SystemExit(f"未在 {RAW} 读到数据，请检查目录")
    ids = sorted(texts)
    with CORPUS.open("w", encoding="utf-8") as fo:
        for i in ids:
            fo.write(json.dumps({"doc_id": i, "text": texts[i]}, ensure_ascii=False) + "\n")

    print("构建 BM25 索引 ...")
    save_pickle(BM25Index().build([texts[i] for i in ids]), BM25_F)

    from FlagEmbedding import BGEM3FlagModel
    model = BGEM3FlagModel(C.BGE_M3_PATH, use_fp16=C.USE_FP16)
    print("BGE-M3 编码 ...")
    out = model.encode([texts[i] for i in ids], batch_size=C.ENCODE_BATCH_SIZE,
                       max_length=512, return_dense=True, return_sparse=False,
                       return_colbert_vecs=False)
    dense = np.asarray(out["dense_vecs"], dtype=np.float32)
    dense /= (np.linalg.norm(dense, axis=1, keepdims=True) + 1e-9)
    np.save(DENSE_F, dense.astype(np.float16))
    META_F.write_text(json.dumps({"doc_ids": ids}, ensure_ascii=False), encoding="utf-8")
    print(f"索引完成，写入 {C.WORK_DIR}")


# ---------------------------------------------------------------- 检索
class Searcher:
    def __init__(self):
        self.ids = json.loads(META_F.read_text(encoding="utf-8"))["doc_ids"]
        self.bm25 = load_pickle(BM25_F)
        self.dense = np.load(DENSE_F)
        from FlagEmbedding import BGEM3FlagModel
        self.model = BGEM3FlagModel(C.BGE_M3_PATH, use_fp16=C.USE_FP16)

    def run(self, text):
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()):
            o = self.model.encode([text[:MAXLEN]], return_dense=True,
                                  return_sparse=False, return_colbert_vecs=False)
        v = np.asarray(o["dense_vecs"][0], dtype=np.float32)
        v /= (np.linalg.norm(v) + 1e-9)
        d_doc = chunk_to_doc(self.dense.astype(np.float32) @ v, self.ids)
        b_doc = chunk_to_doc(self.bm25.search(text[:MAXLEN]), self.ids)
        return {"bm25": topk(b_doc, K), "dense": topk(d_doc, K),
                "rrf(dense+bm25)": topk(fuse_rrf(d_doc, b_doc), K)}


def jac(a, b):
    a, b = set(a[:K]), set(b[:K])
    return len(a & b) / len(a | b) if a | b else np.nan


def run():
    docs = [json.loads(l) for l in CORPUS.open(encoding="utf-8")]
    cands = []
    for d in docs:
        if make_pair(d["text"]):
            cands.append(d)
        if len(cands) >= N_QUERY:
            break
    print(f"含可扰动年利率的查询 {len(cands)} 个")
    if len(cands) < 10:
        raise SystemExit("样本过少，请检查利率正则是否匹配数据集的表述方式")

    s = Searcher()
    rows, examples = [], []
    for d in tqdm(cands, desc="配对扰动"):
        pair = make_pair(d["text"])
        base = s.run(d["text"])
        res = {}
        for name, (txt, desc) in zip(["跨档(决定性)", "同档(对照)"], pair):
            res[name] = s.run(txt)
            examples.append({"doc_id": d["doc_id"], "条件": name, "改动内容": desc,
                             "原文片段": d["text"][:200]})
        for m in ["bm25", "dense", "rrf(dense+bm25)"]:
            for name in res:
                rows.append({"doc_id": d["doc_id"], "method": m, "condition": name,
                             "jaccard": jac(base[m], res[name][m])})

    df = pd.DataFrame(rows)
    df.to_csv(C.RESULT_DIR / "exp3scm_raw.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(examples).to_csv(C.RESULT_DIR / "exp3scm_examples.csv",
                                  index=False, encoding="utf-8-sig")

    print("\n前30篇结果保留比例（Jaccard 均值）：")
    print(df.groupby(["method", "condition"])["jaccard"].mean().unstack().round(4).to_string())

    print("\n配对检验（跨档 − 同档，负值表示跨档改动引起的变化更大）：")
    out = []
    for m in ["bm25", "dense", "rrf(dense+bm25)"]:
        piv = df[df.method == m].pivot(index="doc_id", columns="condition",
                                       values="jaccard").dropna()
        a, b = piv["跨档(决定性)"].values, piv["同档(对照)"].values
        diff, p = paired_randomization_test(a, b)
        lo, hi = bootstrap_ci(a, b)
        print(f"  {m:16s} n={len(piv):3d}  跨档 {a.mean():.4f}  同档 {b.mean():.4f}  "
              f"差值 {diff:+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}")
        out.append({"method": m, "n": len(piv), "跨档保留": a.mean(), "同档保留": b.mean(),
                    "差值": diff, "CI下": lo, "CI上": hi, "p": p})
    pd.DataFrame(out).to_csv(C.RESULT_DIR / "exp3scm_final.csv",
                             index=False, encoding="utf-8-sig")
    print("\n请抽查 results/exp3scm_examples.csv，确认利率确系本案约定利率，"
          "而非逾期利息、违约金或已被法院调整后的利率。")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    {"build": build, "run": run}[cmd]()
