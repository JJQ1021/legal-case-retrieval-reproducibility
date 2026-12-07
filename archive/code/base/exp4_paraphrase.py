# -*- coding: utf-8 -*-
"""
实验四：表述差异测试。

同一案件事实，控方式表述与辩方式表述会不会检出不同的类案？
若重合度低，则"谁来检索、用什么检索词"实质影响类案参考，
这正是"检索方法应当记载、当事人应有异议途径"的事实基础。

分两步：
  step1  生成改写查询 -> work/paraphrases.json，然后必须人工核查忠实度
  step2  读入核查后的文件，比较三种表述的检索结果

用法：
  python exp4_paraphrase.py step1        # 调用大模型改写
  # 人工打开 results/exp4_faithfulness_check.csv 逐条标注是否忠实
  python exp4_paraphrase.py step2        # 只用标注为忠实的样本做分析

不想调 API 也可以手工改写少量查询，按同样格式填入 work/paraphrases.json。
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

import config as C
from evaluate import eval_run, paired_randomization_test
from search_runner import all_methods, load_all

PARA_FILE = C.WORK_DIR / "paraphrases.json"
CHECK_FILE = C.RESULT_DIR / "exp4_faithfulness_check.csv"
MODE = "fact"
ALPHA = 0.5          # 改成 exp1 在 dev 上选出的值

PROMPT = """你是法律文书写作助手。下面是一段刑事案件的案情描述。

请改写成【{stance}】，要求：
1. 不得增加、删除或改变任何事实要素（时间、地点、人物、金额、数量、伤情、情节一律保留）；
2. 只改变措辞、语序和叙述重点；
3. 字数与原文相近；
4. 直接输出改写后的案情，不要任何说明。

原案情：
{text}"""

STANCES = {
    "pros": "偏重不利于被告人的表述，突出行为的危害性与加重情节",
    "def": "偏重有利于被告人的表述，突出从轻情节与行为的有限性",
}


def call_llm(prompt: str) -> str:
    """
    接入你方便的模型。下面给两种写法，二选一，把另一种注释掉。
    注意：改写只是生成实验材料，不参与检索，用什么模型都可以。
    """
    # --- 写法一：OpenAI 兼容接口（含国内中转、本地 vLLM）---
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"],
                    base_url=os.environ.get("OPENAI_BASE_URL"))
    r = client.chat.completions.create(
        model=os.environ.get("LLM_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3)
    return r.choices[0].message.content.strip()

    # --- 写法二：阿里云通义（国内直连更稳）---
    # import dashscope
    # dashscope.api_key = os.environ["DASHSCOPE_API_KEY"]
    # r = dashscope.Generation.call(model="qwen-plus", prompt=prompt)
    # return r.output.text.strip()


def step1():
    queries, _, split = load_all()
    out = {}
    if PARA_FILE.exists():
        out = json.loads(PARA_FILE.read_text(encoding="utf-8"))
    for qid in tqdm(split["test"], desc="生成改写"):
        if qid in out:
            continue
        item = {}
        for key, stance in STANCES.items():
            try:
                item[key] = call_llm(PROMPT.format(stance=stance, text=queries[qid]["text"]))
            except Exception as e:
                print(f"{qid} {key} 生成失败：{e}")
        if item:
            out[qid] = item
            PARA_FILE.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    rows = []
    for qid, v in out.items():
        for key in STANCES:
            rows.append({"qid": qid, "版本": key,
                         "原查询": queries[qid]["text"],
                         "改写后": v.get(key, ""),
                         "是否忠实(人工填 1/0)": "",
                         "备注": ""})
    pd.DataFrame(rows).to_csv(CHECK_FILE, index=False, encoding="utf-8-sig")
    print(f"\n生成完毕。请人工核查 {CHECK_FILE}，"
          f"在「是否忠实」列填 1 或 0，保存后再运行 step2。")


def step2():
    queries, qrels, split = load_all()
    paras = json.loads(PARA_FILE.read_text(encoding="utf-8"))

    # 读入人工核查结果
    keep = set()
    n_total = n_bad = 0
    if CHECK_FILE.exists():
        chk = pd.read_csv(CHECK_FILE)
        col = "是否忠实(人工填 1/0)"
        if col in chk.columns and chk[col].notna().any():
            for _, r in chk.iterrows():
                n_total += 1
                if str(r[col]).strip() in ("1", "1.0"):
                    keep.add((str(r["qid"]), str(r["版本"])))
                else:
                    n_bad += 1
    if not keep:
        print("警告：未读到人工核查结果，本次使用全部改写样本。"
              "论文中必须报告核查情况，请补做核查。")
        keep = {(q, k) for q in paras for k in paras[q]}
    else:
        print(f"人工核查：共 {n_total} 条，剔除不忠实 {n_bad} 条"
              f"（{n_bad / max(n_total,1):.1%}，需写进论文）")

    rows, overlap_rows = [], []
    for qid in tqdm(split["test"], desc="三种表述检索"):
        if qid not in paras:
            continue
        variants = {"原始": queries[qid]["text"]}
        for k in STANCES:
            if (qid, k) in keep and paras[qid].get(k):
                variants["控方表述" if k == "pros" else "辩方表述"] = paras[qid][k]
        if len(variants) < 2:
            continue

        res = {name: all_methods(t, MODE, ALPHA) for name, t in variants.items()}
        methods = list(next(iter(res.values())).keys())

        for m in methods:
            base = res["原始"][m][:30]
            for name in variants:
                if name == "原始":
                    continue
                other = res[name][m][:30]
                inter = len(set(base) & set(other))
                overlap_rows.append({
                    "qid": qid, "method": m, "对比": f"原始 vs {name}",
                    "前30重合数": inter,
                    "Jaccard": inter / len(set(base) | set(other)),
                })
            # 各表述下的检索质量
            for name in variants:
                s, _ = eval_run({qid: res[name][m]}, qrels, [qid])
                rows.append({"qid": qid, "method": m, "表述": name, **s})

    df_ov = pd.DataFrame(overlap_rows)
    df_q = pd.DataFrame(rows)
    df_ov.to_csv(C.RESULT_DIR / "exp4_overlap_raw.csv", index=False, encoding="utf-8-sig")

    summary = df_ov.groupby(["method", "对比"])[["前30重合数", "Jaccard"]].agg(["mean", "std"])
    summary.to_csv(C.RESULT_DIR / "exp4_paraphrase.csv", encoding="utf-8-sig")
    print("\n各方法在不同表述下前30结果的重合情况：")
    print(summary.to_string())

    qual = df_q.groupby(["method", "表述"])[f"ndcg@{C.NDCG_K}"].mean().unstack()
    qual.to_csv(C.RESULT_DIR / "exp4_quality_by_stance.csv", encoding="utf-8-sig")
    print("\n不同表述下的检索质量：")
    print(qual.to_string())
    print("\n实验四完成。若重合度明显偏低，即可支撑「检索词与检索方式应当记载」的论点。")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "step1"
    {"step1": step1, "step2": step2}[cmd]()
