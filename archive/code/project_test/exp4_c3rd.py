# -*- coding: utf-8 -*-
"""
民事版实验四：表述差异测试（C3RD）

与刑事版同一设计，但不使用相关性标注——C3RD 的标注由案由机械派生，
不能用于判断检索结果的对错；本实验只测量"检索结果是否随表述而变化"，
比较的是改动前后前 K 篇结果的重合度，与标注无关。

每个查询生成四个改写：两个独立的中立版（对照）、控方视角、辩方视角。
民事诉讼中对应原告与被告，故立场提示词按原被告改写。

用法：
  export DEEPSEEK_API_KEY=...
  DATASET=c3rd python exp4_c3rd.py step1      # 生成改写（默认抽 120 个查询）
  # 人工核查 results_c3rd/exp4_check.xlsx 中"需人工核查=是"的行
  DATASET=c3rd python exp4_c3rd.py step2      # 检索与统计
"""
import difflib
import json
import os
import random
import sys
import threading

import numpy as np
import pandas as pd
import statsmodels.api as sm
from tqdm import tqdm

import config as C
from evaluate import bootstrap_ci, paired_randomization_test
from exp4_paraphrase import (MODEL, SAMPLE_RATIO, auto_check, call_llm)
from search_runner import all_methods, load_all

N_QUERIES = int(os.environ.get("N_QUERIES", "120"))   # 控制 API 调用量
MODE = "fact"
K = 30
METHODS = ["bm25", "dense", "rrf(dense+bm25)"]
N_WORKERS = 4

PARA_FILE = C.WORK_DIR / "exp4_paraphrases.json"
CHECK_FILE = C.RESULT_DIR / "exp4_check.xlsx"
SAMPLE_FILE = C.WORK_DIR / "exp4_sample_qids.json"

# 民事版立场：原告方 / 被告方
STANCES = {
    "neutral1": "中立、客观的法院查明事实式表述，只调整措辞和语序，不偏向任何一方",
    "neutral2": "中立、客观的法院查明事实式表述，只调整措辞和语序，不偏向任何一方",
    "pros": "原告方的表述，在不改变事实的前提下，侧重描述被告的违约或侵权行为及给原告造成的损失",
    "def": "被告方的表述，在不改变事实的前提下，侧重描述对被告有利的情节和被告履行的部分",
}
SYSTEM = "你是一名严谨的民事法律文书写作助手。你只改变表述方式，绝不增加、删除或改变任何事实。"
PROMPT = """请将下面这段民事案件事实改写为【{stance}】。

硬性要求：
1. 所有事实要素必须完整保留且不得改变：时间、当事人、金额、数量、利率、期限、合同条款、履行情况；
2. 所有数字必须与原文完全一致，写法与原文相同，不得换算单位；
3. 不得添加原文没有的事实，不得添加案由、法律关系性质、"违约""侵权"等法律定性；
4. 字数与原文大致相当；
5. 只输出改写后的案件事实，不要任何标题、说明或引号。

原文：
{text}"""


def call(text, stance):
    """复用刑事版的调用与重试逻辑，但替换为民事提示词。"""
    import exp4_paraphrase as base
    old_s, old_p, old_st = base.SYSTEM, base.PROMPT, base.STANCES
    base.SYSTEM, base.PROMPT, base.STANCES = SYSTEM, PROMPT, STANCES
    try:
        return call_llm(text, stance)
    finally:
        base.SYSTEM, base.PROMPT, base.STANCES = old_s, old_p, old_st


def pick_qids(queries):
    if SAMPLE_FILE.exists():
        return json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
    rng = random.Random(C.RANDOM_SEED)
    qids = sorted(queries)
    sel = sorted(rng.sample(qids, min(N_QUERIES, len(qids))))
    SAMPLE_FILE.write_text(json.dumps(sel, ensure_ascii=False), encoding="utf-8")
    return sel


# ---------------------------------------------------------------- step1
def step1():
    queries, _, _ = load_all()
    qids = pick_qids(queries)
    paras = json.loads(PARA_FILE.read_text(encoding="utf-8")) if PARA_FILE.exists() else {}
    lock = threading.Lock()
    tasks = [(q, s) for q in qids for s in STANCES if not paras.get(q, {}).get(s)]
    print(f"模型 {MODEL}，查询 {len(qids)} 个，待生成改写 {len(tasks)} 条")

    from concurrent.futures import ThreadPoolExecutor, as_completed
    failed = []
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(call, queries[q]["text"], s): (q, s) for q, s in tasks}
        for f in tqdm(as_completed(futs), total=len(futs), desc="调用 DeepSeek"):
            q, s = futs[f]
            try:
                out = f.result()
            except Exception as e:
                failed.append(str(e))
                continue
            with lock:
                paras.setdefault(q, {})[s] = out
                PARA_FILE.write_text(json.dumps(paras, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    if failed:
        print(f"失败 {len(failed)} 条，重跑 step1 会自动补齐。示例：{failed[0]}")

    rng = random.Random(C.RANDOM_SEED)
    rows = []
    for q in qids:
        for s in STANCES:
            new = paras.get(q, {}).get(s)
            if not new:
                continue
            rows.append({"qid": q, "版本": s, "案由": queries[q].get("crime", ""),
                         "原文": queries[q]["text"], "改写": new,
                         "自动核查": auto_check(queries[q]["text"], new), "抽样": ""})
    df = pd.DataFrame(rows)
    idx = rng.sample(range(len(df)), int(len(df) * SAMPLE_RATIO))
    df.loc[idx, "抽样"] = "是"
    df["需人工核查"] = np.where((df["自动核查"] != "通过") | (df["抽样"] == "是"), "是", "")
    df["人工核查(1忠实/0不忠实)"] = ""
    df["备注"] = ""
    df = df.sort_values(["需人工核查", "qid", "版本"], ascending=[False, True, True])
    with pd.ExcelWriter(CHECK_FILE, engine="openpyxl") as w:
        df.to_excel(w, index=False, sheet_name="核查")
        ws = w.sheets["核查"]
        for col, wd in zip("ABCDEFGHIJ", [8, 10, 18, 58, 58, 34, 6, 10, 14, 20]):
            ws.column_dimensions[col].width = wd
    print(f"\n已生成 {CHECK_FILE}，共 {len(df)} 条")
    print(f"自动核查通过 {(df['自动核查'] == '通过').sum()} 条，"
          f"标记问题 {(df['自动核查'] != '通过').sum()} 条，"
          f"需人工核查 {(df['需人工核查'] == '是').sum()} 条")


# ---------------------------------------------------------------- step2
def jac(a, b):
    a, b = set(a[:K]), set(b[:K])
    return len(a & b) / len(a | b) if a | b else np.nan


def sim(a, b):
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def step2():
    queries, _, _ = load_all()
    paras = json.loads(PARA_FILE.read_text(encoding="utf-8"))
    chk = pd.read_excel(CHECK_FILE, sheet_name="核查", dtype=str, keep_default_na=False)
    col = "人工核查(1忠实/0不忠实)"
    chk[col] = chk[col].str.strip().str.replace(r"\.0$", "", regex=True)
    manual = chk[col].isin(["1", "0"])
    chk["keep"] = np.where(manual, chk[col] == "1", chk["自动核查"] == "通过")
    kept = {(r.qid, r.版本) for r in chk.itertuples() if r.keep}

    samp = chk[(chk["抽样"] == "是") & manual]
    print("忠实度核查：")
    print(f"  人工核查 {manual.sum()} 条，其中随机抽样 {len(samp)} 条")
    if len(samp):
        print(f"  抽样忠实率 {(samp[col] == '1').mean():.1%}（写进论文）")
    print(f"  最终保留 {int(chk['keep'].sum())} / {len(chk)} 条")
    if manual.sum() == 0:
        print("  警告：尚未人工核查，当前结果仅依赖自动核查")

    usable = [q for q in pick_qids(queries) if all((q, s) in kept for s in STANCES)]
    print(f"\n四个版本全部保留的查询：{len(usable)} 个")

    rows = []
    for q in tqdm(usable, desc="五个版本检索"):
        res = {"原始": all_methods(queries[q]["text"], MODE, alpha=0.5)}
        for s in STANCES:
            res[s] = all_methods(paras[q][s], MODE, alpha=0.5)
        for m in METHODS:
            rows.append({
                "qid": q, "method": m, "案由": queries[q].get("crime", ""),
                "J_中立1_中立2": jac(res["neutral1"][m], res["neutral2"][m]),
                "J_原被": jac(res["pros"][m], res["def"][m]),
                "J_原_中立1": jac(res["原始"][m], res["neutral1"][m]),
                "T_中立对": sim(paras[q]["neutral1"], paras[q]["neutral2"]),
                "T_原被对": sim(paras[q]["pros"], paras[q]["def"]),
            })
    df = pd.DataFrame(rows)
    df.to_csv(C.RESULT_DIR / "exp4_raw.csv", index=False, encoding="utf-8-sig")

    print("\n前30篇结果重合度（Jaccard 均值）：")
    print(df.groupby("method")[["J_中立1_中立2", "J_原被", "J_原_中立1"]].mean().round(4).to_string())
    print("\n换算：前30篇中平均有几篇不同")
    for m in METHODS:
        s = df[df.method == m]
        for c, name in [("J_中立1_中立2", "两个中立版"), ("J_原被", "原告版与被告版")]:
            shared = (2 * K * s[c] / (1 + s[c])).mean()
            print(f"  {m:16s} {name}：不同 {K - shared:.1f} 篇")

    out = []
    print("\n核心检验：原被重合度 − 中立重合度")
    for m in METHODS:
        s = df[df.method == m]
        a, b = s["J_原被"].values, s["J_中立1_中立2"].values
        d, p = paired_randomization_test(a, b)
        lo, hi = bootstrap_ci(a, b)
        print(f"  {m:16s} n={len(s):3d}  差值 {d:+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}")
        out.append({"检验": "原被−中立", "method": m, "n": len(s), "差值": d,
                    "CI下": lo, "CI上": hi, "p": p})

    print("\n控制文本差异后的立场效应（查询内差分回归）：")
    for m in METHODS:
        s = df[df.method == m]
        dJ = (s["J_原被"] - s["J_中立1_中立2"]).values
        dT = (s["T_原被对"] - s["T_中立对"]).values
        fit = sm.OLS(dJ, sm.add_constant(dT)).fit(cov_type="HC3")
        b0, b1 = fit.params
        lo, hi = fit.conf_int()[0]
        print(f"  {m:16s} 立场效应 {b0:+.4f} CI [{lo:+.4f}, {hi:+.4f}] p={fit.pvalues[0]:.4f}；"
              f"文本相似度系数 {b1:+.3f} (p={fit.pvalues[1]:.4f})")
        out.append({"检验": "控制文本差异后的立场效应", "method": m, "n": len(s), "差值": b0,
                    "CI下": lo, "CI上": hi, "p": fit.pvalues[0]})

    pd.DataFrame(out).to_csv(C.RESULT_DIR / "exp4_tests.csv", index=False, encoding="utf-8-sig")
    print("\n结果已保存到 results_c3rd/exp4_raw.csv、exp4_tests.csv")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "step1"
    {"step1": step1, "step2": step2}[cmd]()
