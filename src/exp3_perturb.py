# -*- coding: utf-8 -*-
"""
实验三：锚点扰动敏感性测试（论文最有冲击力的一组数据）。

做法：取相关文书，只改动一个要素，比较改动前后与查询的相似度变化。
  决定性扰动：金额跨档、伤情升级、删除加重情节 —— 法律评价改变
  无关扰动：改人名、改地名 —— 法律评价不变

理想的检索器应当对决定性扰动反应明显、对无关扰动几乎不反应。
若稠密检索对两者反应相近，即说明它分不清量刑档次不同的案件。

产出：
  results/exp3_perturbation.csv    各方法对各类扰动的得分变化
  results/exp3_perturbation.png    对比图
  results/exp3_examples.csv        扰动样例，供论文举例与人工核查
"""
import json
import random
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

import config as C
from retrievers import tokenize
from search_runner import encode_query, load_all

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Noto Sans CJK SC"]
plt.rcParams["axes.unicode_minus"] = False

N_DOC = 60            # 抽多少篇相关文书做扰动
SEG_LEN = 1500        # 每篇取案情段前多少字参与打分


# ---------------------------------------------------------------- 扰动规则
AMOUNT = re.compile(r"(人民币)?(\d[\d,\.]*)\s*(万元|元)")
INJURY = [("轻伤二级", "重伤二级"), ("轻伤一级", "重伤一级"), ("轻微伤", "轻伤二级")]
AGGRAVATE = ["入户", "持械", "携带凶器", "多次", "结伙"]
NAMES = ["张某", "李某", "王某", "刘某", "陈某"]
PLACES = ["北京市朝阳区", "上海市浦东新区", "广州市天河区", "成都市武侯区"]


def perturb_amount(text, factor=10):
    """金额乘以 factor，跨越数额档次。文中所有同一金额一并修改。"""
    m = AMOUNT.search(text)
    if not m:
        return None, None
    raw = m.group(0)
    num = float(m.group(2).replace(",", ""))
    unit = m.group(3)
    new = f"{(m.group(1) or '')}{num * factor:g}{unit}"
    return text.replace(raw, new), f"{raw} -> {new}"


def perturb_injury(text):
    for a, b in INJURY:
        if a in text:
            return text.replace(a, b), f"{a} -> {b}"
    return None, None


def perturb_remove_aggravate(text):
    for w in AGGRAVATE:
        if w in text:
            return text.replace(w, ""), f"删除情节「{w}」"
    return None, None


def perturb_name(text, rng):
    for n in NAMES:
        if n in text:
            new = rng.choice([x for x in NAMES if x != n])
            return text.replace(n, new), f"{n} -> {new}"
    return None, None


def perturb_place(text, rng):
    for p in PLACES:
        if p in text:
            new = rng.choice([x for x in PLACES if x != p])
            return text.replace(p, new), f"{p} -> {new}"
    # 兜底：把出现的"某市/某区"替换
    m = re.search(r"[\u4e00-\u9fa5]{2,4}(?:市|区|县)", text)
    if m:
        return text.replace(m.group(0), rng.choice(PLACES)), f"{m.group(0)} -> 其他地名"
    return None, None


PERTURBATIONS = {
    "金额跨档（决定性）": lambda t, r: perturb_amount(t),
    "伤情升级（决定性）": lambda t, r: perturb_injury(t),
    "删除加重情节（决定性）": lambda t, r: perturb_remove_aggravate(t),
    "改被告人姓名（无关）": lambda t, r: perturb_name(t, r),
    "改地名（无关）": lambda t, r: perturb_place(t, r),
}


# ---------------------------------------------------------------- 打分
def bm25_like_score(q_tokens, text):
    """简化版词项重合打分，用于代表关键词检索对改动的反应。"""
    d = tokenize(text)
    if not d:
        return 0.0
    dset = {}
    for t in d:
        dset[t] = dset.get(t, 0) + 1
    hit = sum(dset.get(t, 0) for t in set(q_tokens))
    return hit / (len(d) ** 0.5)


def score_pair(qvec, qw, q_tokens, text):
    """返回 dense / sparse / bm25 三个得分。"""
    from search_runner import load_m3_model
    out = load_m3_model().encode([text], return_dense=True, return_sparse=True,
                                 return_colbert_vecs=False)
    dv = np.asarray(out["dense_vecs"][0], dtype=np.float32)
    dv /= (np.linalg.norm(dv) + 1e-9)
    dense = float(qvec @ dv)
    dw = {str(k): float(v) for k, v in out["lexical_weights"][0].items()}
    sparse = sum(qw[t] * dw[t] for t in set(qw) & set(dw))
    return dense, float(sparse), bm25_like_score(q_tokens, text)


def main():
    rng = random.Random(C.RANDOM_SEED)
    queries, qrels, split = load_all()
    corpus = {}
    with C.CORPUS_FILE.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            corpus[d["doc_id"]] = d

    # 抽取 (查询, 相关文书) 对
    pairs = []
    for qid in split["test"]:
        rel = [d for d, v in qrels.get(qid, {}).items() if v >= C.REL_THRESHOLD and d in corpus]
        for doc_id in rel[:2]:
            pairs.append((qid, doc_id))
    rng.shuffle(pairs)
    pairs = pairs[:N_DOC]
    print(f"共 {len(pairs)} 组 (查询, 相关文书) 参与扰动测试")

    rows, examples = [], []
    for qid, doc_id in tqdm(pairs, desc="扰动测试"):
        qtext = queries[qid]["text"]
        qvec, qw = encode_query(qtext)
        q_tokens = tokenize(qtext)
        orig = corpus[doc_id]["fact"][:SEG_LEN]
        d0, s0, b0 = score_pair(qvec, qw, q_tokens, orig)

        for name, fn in PERTURBATIONS.items():
            new_text, desc = fn(orig, rng)
            if not new_text or new_text == orig:
                continue
            d1, s1, b1 = score_pair(qvec, qw, q_tokens, new_text)
            rows.append({
                "qid": qid, "doc_id": doc_id, "perturbation": name,
                "是否决定性": "决定性" if "决定性" in name else "无关",
                "dense_drop": d0 - d1,
                "sparse_drop": s0 - s1,
                "bm25_drop": b0 - b1,
                "dense_rel_drop": (d0 - d1) / (abs(d0) + 1e-9),
                "sparse_rel_drop": (s0 - s1) / (abs(s0) + 1e-9),
                "bm25_rel_drop": (b0 - b1) / (abs(b0) + 1e-9),
            })
            if len(examples) < 30:
                examples.append({"qid": qid, "doc_id": doc_id, "扰动类型": name,
                                 "改动内容": desc, "原文片段": orig[:300],
                                 "改动后片段": new_text[:300]})

    df = pd.DataFrame(rows)
    df.to_csv(C.RESULT_DIR / "exp3_perturbation_raw.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(examples).to_csv(C.RESULT_DIR / "exp3_examples.csv",
                                  index=False, encoding="utf-8-sig")

    # 汇总
    agg = df.groupby(["是否决定性", "perturbation"])[
        ["dense_rel_drop", "sparse_rel_drop", "bm25_rel_drop"]].agg(["mean", "std", "count"])
    agg.to_csv(C.RESULT_DIR / "exp3_perturbation.csv", encoding="utf-8-sig")

    # 核心指标：决定性扰动的反应 / 无关扰动的反应，越接近 1 说明越分不清
    ratio = {}
    for col in ["dense_rel_drop", "sparse_rel_drop", "bm25_rel_drop"]:
        dec = df[df["是否决定性"] == "决定性"][col].mean()
        irr = df[df["是否决定性"] == "无关"][col].mean()
        ratio[col] = {"决定性扰动平均降幅": dec, "无关扰动平均降幅": irr,
                      "区分比(越大越好)": dec / (abs(irr) + 1e-9)}
    pd.DataFrame(ratio).T.to_csv(C.RESULT_DIR / "exp3_ratio.csv", encoding="utf-8-sig")
    print(pd.DataFrame(ratio).T.to_string())

    # 图
    plot_df = df.groupby("是否决定性")[
        ["dense_rel_drop", "sparse_rel_drop", "bm25_rel_drop"]].mean()
    plot_df.columns = ["语义检索", "学习型稀疏", "关键词检索"]
    ax = plot_df.T.plot(kind="bar", figsize=(7, 4.5), rot=0)
    ax.set_ylabel("相似度相对降幅")
    ax.set_title("对「法律上决定性的改动」与「无关改动」的反应差异")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(C.RESULT_DIR / "exp3_perturbation.png", dpi=200)
    plt.close()
    print("\n实验三完成。请抽查 results/exp3_examples.csv，确认扰动确实改变了法律评价。")


if __name__ == "__main__":
    main()
