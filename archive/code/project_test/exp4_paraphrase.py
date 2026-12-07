# -*- coding: utf-8 -*-
"""
实验四：表述差异测试（DeepSeek 版）

问题：同一案件事实，控方式表述与辩方式表述，会检出不同的类案吗？
设计：每个查询生成四个改写版本
  neutral1 / neutral2  两个独立的中立改写（对照：纯措辞差异带来的变化）
  pros                 控方视角改写
  def                  辩方视角改写
核心比较：控辩两版前 30 篇的重合度，是否低于两个中立版之间的重合度。
         若是，说明"立场"本身而不仅是"措辞"影响了检索结果。

用法：
  export DEEPSEEK_API_KEY=你的密钥
  python exp4_paraphrase.py step1     # 调用 DeepSeek 生成改写，并自动核查
  # 人工核查 results/exp4_check.xlsx 中"需人工核查=是"的行
  python exp4_paraphrase.py step2     # 检索与统计分析
"""
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from tqdm import tqdm

import config as C

# ---------------------------------------------------------------- 配置
MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
BASE_URL = "https://api.deepseek.com"
TEMPERATURE = 0.3          # 低温度保证忠实，同时让两个中立版之间有自然差异
N_WORKERS = 4              # 并发数，遇到限流报错就调小
SAMPLE_RATIO = 0.2         # 随机抽取 20% 的改写做人工核查，估计忠实率

PARA_FILE = C.WORK_DIR / "exp4_paraphrases.json"
CHECK_FILE = C.RESULT_DIR / "exp4_check.xlsx"
MODE = "fact"
K = 30
METHODS = ["bm25", "dense", "rrf(dense+bm25)"]

SYSTEM = "你是一名严谨的刑事法律文书写作助手。你只改变表述方式，绝不增加、删除或改变任何事实。"
STANCES = {
    "neutral1": "中立、客观的法院查明事实式表述，只调整措辞和语序，不偏向任何一方",
    "neutral2": "中立、客观的法院查明事实式表述，只调整措辞和语序，不偏向任何一方",
    "pros": "公诉机关视角的表述，在不改变事实的前提下，侧重描述行为的危害性和对被害人造成的影响",
    "def": "辩护人视角的表述，在不改变事实的前提下，侧重描述对被告人有利的情节和行为的有限性",
}
PROMPT = """请将下面这段刑事案件事实改写为【{stance}】。

硬性要求：
1. 所有事实要素必须完整保留且不得改变：时间、地点、人物、金额、数量、重量、伤情等级、血液酒精含量、次数、情节；
2. 所有数字必须与原文完全一致，且写法与原文相同：原文写作中文数字的保留中文数字，写作阿拉伯数字的保留阿拉伯数字，不得换算单位；
3. 不得添加原文没有的事实，不得添加罪名、法定刑档次、"情节严重""危害社会""主观恶性"等法律定性或法律评价；
4. 字数与原文大致相当；
5. 只输出改写后的案件事实，不要任何标题、说明或引号。

原文：
{text}"""


# ---------------------------------------------------------------- 调用 DeepSeek
_client = None


def get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        key = os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise SystemExit("未设置环境变量 DEEPSEEK_API_KEY，请先执行：export DEEPSEEK_API_KEY=你的密钥")
        _client = OpenAI(api_key=key, base_url=BASE_URL)
    return _client


def call_llm(text, stance, retries=4):
    err = None
    for i in range(retries):
        try:
            r = get_client().chat.completions.create(
                model=MODEL,
                temperature=TEMPERATURE,
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": PROMPT.format(stance=STANCES[stance], text=text)}],
            )
            out = (r.choices[0].message.content or "").strip().strip("“”\"")
            if out:
                return out
            err = "返回为空"
        except Exception as e:
            err = e
        time.sleep(2 ** i)
    raise RuntimeError(f"调用失败：{err}")


def test_api():
    """先用一句话测试密钥和模型名是否可用。"""
    r = get_client().chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "user", "content": "请只回复两个字：可用"}])
    print(f"模型 {MODEL} 返回：{r.choices[0].message.content}")


# ---------------------------------------------------------------- 自动核查
# 比较前先统一中文数字与"万"的写法，避免"四万元"与"40000元"被误报
DIG = {"零":0,"〇":0,"一":1,"二":2,"两":2,"三":3,"四":4,"五":5,"六":6,"七":7,"八":8,"九":9}
UNITS = {"十":10,"百":100,"千":1000}
CN = re.compile(r"[零〇一二两三四五六七八九十百千万]+")

def cn2num(s):
    if not any(u in s for u in "十百千万"):
        return "".join(str(DIG[c]) for c in s if c in DIG)
    total, section, num = 0, 0, 0
    for ch in s:
        if ch in DIG: num = DIG[ch]
        elif ch in UNITS:
            section += (num if num else 1) * UNITS[ch]; num = 0
        elif ch == "万":
            total += (section + num) * 10000; section = num = 0
    return str(total + section + num)

def normalize(t):
    t = t.replace(",", "").replace("，", "，")
    t = re.sub(r"(\d+(?:\.\d+)?)万", lambda m: fmt(float(m.group(1)) * 10000), t)
    t = CN.sub(lambda m: cn2num(m.group(0)), t)
    t = re.sub(r"(\d+)分之(\d+)", r"\2/\1", t)
    return t

def fmt(x):
    return str(int(x)) if abs(x - round(x)) < 1e-9 else f"{x:.2f}".rstrip("0").rstrip(".")

UNIT = r"(?:次|起|人|名|辆|间|笔|刀|处|克|千克|公斤|元|条|张|部|台|只|发|枪|颗|包|袋|瓶|根|块|级|周岁|岁|米|个月|年|天|日|小时)"
NUM = re.compile(r"\d+(?:\.\d+)?")
SMALL = re.compile(r"(?<![\d.])(\d)(?=" + UNIT + ")")

def numbers(t):
    t = normalize(t)
    big = {n for n in NUM.findall(t) if len(n.split(".")[0]) >= 2 or "." in n}
    small = set(SMALL.findall(t))
    return big | small

INJ = re.compile(r"轻微伤|轻伤[一二]级|重伤[一二]级|轻伤|重伤|死亡")
CIRC = ["入户", "持械", "持刀", "多次", "自首", "坦白", "累犯", "谅解", "退赃",
        "赔偿", "醉酒", "逃逸", "未遂", "主犯", "从犯", "认罪认罚"]
LEGAL = re.compile(r"情节(?:特别)?(?:严重|恶劣|较轻|轻微)|数额(?:特别)?(?:较大|巨大)|危害社会|社会危害|"
                   r"社会管理秩序|公共秩序|主观恶性|人身危险性|构成\S{0,10}罪|涉嫌\S{0,10}罪|应当从(?:轻|重)|依法从(?:轻|重)")

def auto_check(orig, new):
    p = []
    on, nn = numbers(orig), numbers(new)
    if on - nn: p.append("缺失数字:" + ",".join(sorted(on - nn))[:60])
    if nn - on: p.append("新增数字:" + ",".join(sorted(nn - on))[:60])
    oi, ni = set(INJ.findall(orig)), set(INJ.findall(new))
    if oi != ni: p.append(f"伤情不一致:{sorted(oi)}→{sorted(ni)}")
    oc, nc = {w for w in CIRC if w in orig}, {w for w in CIRC if w in new}
    if nc - oc: p.append("新增情节词:" + ",".join(sorted(nc - oc)))
    if oc - nc: p.append("缺失情节词:" + ",".join(sorted(oc - nc)))
    ol, nl = set(LEGAL.findall(orig)), set(LEGAL.findall(new))
    if nl - ol: p.append("新增法律评价:" + ",".join(sorted(nl - ol)))
    r = len(new) / max(len(orig), 1)
    if r < 0.6 or r > 1.6: p.append(f"长度比{r:.2f}")
    return "通过" if not p else "；".join(p)


# ---------------------------------------------------------------- step1
def step1():
    from search_runner import load_all
    queries, _, split = load_all()
    qids = split["dev"] + split["test"]
    paras = json.loads(PARA_FILE.read_text(encoding="utf-8")) if PARA_FILE.exists() else {}
    lock = threading.Lock()

    tasks = [(q, s) for q in qids for s in STANCES if not paras.get(q, {}).get(s)]
    print(f"模型 {MODEL}，共需生成 {len(tasks)} 条改写（已完成的会跳过）")

    def work(q, s):
        return q, s, call_llm(queries[q]["text"], s)

    failed = []
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(work, q, s) for q, s in tasks]
        for f in tqdm(as_completed(futs), total=len(futs), desc="调用 DeepSeek"):
            try:
                q, s, out = f.result()
            except Exception as e:
                failed.append(str(e))
                continue
            with lock:
                paras.setdefault(q, {})[s] = out
                PARA_FILE.write_text(json.dumps(paras, ensure_ascii=False, indent=1), encoding="utf-8")
    if failed:
        print(f"有 {len(failed)} 条失败，重新运行 step1 会自动补齐。示例错误：{failed[0]}")

    # 生成核查表
    rng = random.Random(C.RANDOM_SEED)
    rows = []
    for q in qids:
        for s in STANCES:
            new = paras.get(q, {}).get(s)
            if not new:
                continue
            rows.append({"qid": q, "版本": s, "原文": queries[q]["text"], "改写": new,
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
        for col, wd in zip("ABCDEFGHI", [8, 10, 60, 60, 36, 6, 10, 14, 20]):
            ws.column_dimensions[col].width = wd

    print(f"\n已生成 {CHECK_FILE}，共 {len(df)} 条改写")
    print(f"自动核查通过 {(df['自动核查'] == '通过').sum()} 条，标记问题 {(df['自动核查'] != '通过').sum()} 条")
    print(f"需人工核查 {(df['需人工核查'] == '是').sum()} 条（自动标记的全部 + 随机抽样 {len(idx)} 条，两者可能重叠）")


# ---------------------------------------------------------------- step2
def jac(a, b):
    a, b = set(a[:K]), set(b[:K])
    return len(a & b) / len(a | b) if a | b else np.nan


def step2():
    from evaluate import bootstrap_ci, eval_run, paired_randomization_test
    from search_runner import all_methods, load_all
    queries, qrels, split = load_all()
    qids = split["dev"] + split["test"]
    paras = json.loads(PARA_FILE.read_text(encoding="utf-8"))
    chk = pd.read_excel(CHECK_FILE, sheet_name="核查", dtype=str, keep_default_na=False)
    col = "人工核查(1忠实/0不忠实)"
    chk[col] = chk[col].str.strip().str.replace(r"\.0$", "", regex=True)

    # 保留规则：人工核查过的以人工为准；未人工核查的，自动核查通过才保留
    manual = chk[col].isin(["1", "0"])
    chk["keep"] = np.where(manual, chk[col] == "1", chk["自动核查"] == "通过")
    kept = {(r.qid, r.版本) for r in chk.itertuples() if r.keep}

    samp = chk[(chk["抽样"] == "是") & manual]
    print("忠实度核查：")
    print(f"  人工核查 {manual.sum()} 条，其中随机抽样 {len(samp)} 条")
    if len(samp):
        print(f"  随机抽样中判为忠实的比例：{(samp[col] == '1').mean():.1%}（用于估计整体忠实率，需写进论文）")
    auto_bad = chk["自动核查"] != "通过"
    print(f"  自动核查标记问题 {auto_bad.sum()} 条，其中经人工确认忠实而保留 {(auto_bad & (chk[col] == '1')).sum()} 条")
    print(f"  最终保留 {int(chk['keep'].sum())} / {len(chk)} 条")
    if manual.sum() == 0:
        print("  警告：尚未进行任何人工核查，当前结果仅依赖自动核查，不能直接写进论文。")

    orig_runs = json.loads((C.WORK_DIR / f"runs_all_{MODE}.json").read_text(encoding="utf-8"))
    rows, only_rows = [], []
    usable = [q for q in qids if all((q, s) in kept for s in STANCES)]
    print(f"\n四个版本全部保留的查询：{len(usable)} 个，用于分析")

    for q in tqdm(usable, desc="四个版本分别检索"):
        res = {"原始": {m: orig_runs[q][m] for m in METHODS}}
        for s in STANCES:
            r = all_methods(paras[q][s], MODE, alpha=0.5)
            res[s] = {m: r[m] for m in METHODS}
        rel = {d for d, v in qrels.get(q, {}).items() if v >= C.REL_THRESHOLD}
        for m in METHODS:
            row = {"qid": q, "method": m,
                   "J_中立1_中立2": jac(res["neutral1"][m], res["neutral2"][m]),
                   "J_控_辩": jac(res["pros"][m], res["def"][m]),
                   "J_原_中立1": jac(res["原始"][m], res["neutral1"][m]),
                   "J_原_控": jac(res["原始"][m], res["pros"][m]),
                   "J_原_辩": jac(res["原始"][m], res["def"][m])}
            for s in ["原始", "neutral1", "pros", "def"]:
                ev, _ = eval_run({q: res[s][m]}, qrels, [q])
                row[f"ndcg_{s}"] = ev[f"ndcg@{C.NDCG_K}"]
            rows.append(row)
            tp, td = set(res["pros"][m][:K]) & rel, set(res["def"][m][:K]) & rel
            n1, n2 = set(res["neutral1"][m][:K]) & rel, set(res["neutral2"][m][:K]) & rel
            only_rows.append({"qid": q, "method": m,
                              "控辩检出相关类案并集": len(tp | td), "仅一方检出": len(tp ^ td),
                              "中立两版并集": len(n1 | n2), "中立仅一版检出": len(n1 ^ n2)})

    df = pd.DataFrame(rows)
    od = pd.DataFrame(only_rows)
    df.to_csv(C.RESULT_DIR / "exp4_raw.csv", index=False, encoding="utf-8-sig")
    od.to_csv(C.RESULT_DIR / "exp4_only_one_side.csv", index=False, encoding="utf-8-sig")

    print("\n前30篇结果重合度（Jaccard 均值）：")
    jcols = ["J_中立1_中立2", "J_控_辩", "J_原_中立1", "J_原_控", "J_原_辩"]
    print(df.groupby("method")[jcols].mean().round(4).to_string())

    tests = []
    print("\n核心检验：控辩重合度 − 中立两版重合度（负值表示立场差异带来的变化超过纯措辞差异）")
    for m in METHODS:
        s = df[df.method == m]
        a, b = s["J_控_辩"].values, s["J_中立1_中立2"].values
        d, p = paired_randomization_test(a, b)
        lo, hi = bootstrap_ci(a, b)
        print(f"  {m:16s} n={len(s):3d}  差值 {d:+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}")
        tests.append({"检验": "控辩重合度−中立重合度", "method": m, "n": len(s),
                      "差值": d, "CI下": lo, "CI上": hi, "p": p})

    print("\n检索质量：控方版 − 辩方版 NDCG@30")
    for m in METHODS:
        s = df[df.method == m]
        d, p = paired_randomization_test(s["ndcg_pros"].values, s["ndcg_def"].values)
        lo, hi = bootstrap_ci(s["ndcg_pros"].values, s["ndcg_def"].values)
        print(f"  {m:16s} 控方 {s['ndcg_pros'].mean():.4f}  辩方 {s['ndcg_def'].mean():.4f}  "
              f"差值 {d:+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  p={p:.4f}")
        tests.append({"检验": "控方NDCG−辩方NDCG", "method": m, "n": len(s),
                      "差值": d, "CI下": lo, "CI上": hi, "p": p})

    print("\n相关类案中仅被一方检出的比例（前30篇）：")
    for m in METHODS:
        s = od[od.method == m]
        r1 = s["仅一方检出"].sum() / max(s["控辩检出相关类案并集"].sum(), 1)
        r2 = s["中立仅一版检出"].sum() / max(s["中立两版并集"].sum(), 1)
        print(f"  {m:16s} 控辩之间 {r1:.1%}   两个中立版之间 {r2:.1%}")

    pd.DataFrame(tests).to_csv(C.RESULT_DIR / "exp4_tests.csv", index=False, encoding="utf-8-sig")
    print("\n结果已保存到 results/exp4_raw.csv、exp4_tests.csv、exp4_only_one_side.csv")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "step1"
    {"test": test_api, "step1": step1, "step2": step2}[cmd]()
