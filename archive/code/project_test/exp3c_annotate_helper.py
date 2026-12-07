# -*- coding: utf-8 -*-
"""
生成实验三的人工标注表：results/exp3c_annotate.xlsx

每行附上：
  上下文      改动的金额 / 伤情 / 酒精含量在原案情中前后各 50 字
  参考档次    对几个常见罪名，按司法解释数额幅度的下限与上限分别判断是否跨档
  建议        规则明确时给出 1 / 0 建议，不明确时写"需人工判断"

最终以"人工标注"列为准，建议列只是参考。
数额标准仅列常见罪名，且各地执行标准不同，务必核对司法解释原文。
"""
import json
import re

import pandas as pd

import config as C

# 各罪名数额档次：(较大, 巨大, 特别巨大)，分别给出司法解释幅度的下限与上限
# 请核对：盗窃 2013 年解释；诈骗 2011 年解释；敲诈勒索 2013 年解释；贪污受贿 2016 年解释
TIERS = {
    "盗窃":   ([1000, 30000, 300000], [3000, 100000, 500000]),
    "诈骗":   ([3000, 30000, 500000], [10000, 100000, 500000]),
    "敲诈勒索": ([2000, 30000, 300000], [5000, 100000, 500000]),
    "受贿":   ([30000, 200000, 3000000], [30000, 200000, 3000000]),
    "贪污":   ([30000, 200000, 3000000], [30000, 200000, 3000000]),
}
# 这些罪名的数额标准不同或另有规定，不套用上表
EXCLUDE = ["信用卡诈骗", "合同诈骗", "非国家工作人员受贿", "集资诈骗", "贷款诈骗"]

AMT = re.compile(r"([\d\.]+)\s*(万元|元)")


def to_yuan(s):
    m = AMT.search(s)
    if not m:
        return None
    v = float(m.group(1))
    return v * 10000 if m.group(2) == "万元" else v


def tier(x, bounds):
    return sum(x >= b for b in bounds)


def amount_suggest(crime, cond, change):
    if " -> " not in change:
        return "", "需人工判断"
    old_s, new_s = change.split(" -> ", 1)
    old, new = to_yuan(old_s), to_yuan(new_s)
    if old is None or new is None:
        return "", "需人工判断"
    if any(x in crime for x in EXCLUDE):
        return "该罪名标准另行规定", "需人工判断"
    key = next((k for k in TIERS if k in crime), None)
    if key is None:
        return "表中无该罪名标准", "需人工判断（先确认是否为定罪量刑数额）"
    lo, hi = TIERS[key]
    t = [(tier(old, b), tier(new, b)) for b in (lo, hi)]
    cross = [a != b for a, b in t]
    desc = f"{key}：按下限 {t[0][0]}→{t[0][1]}档，按上限 {t[1][0]}→{t[1][1]}档"
    want_cross = cond.startswith("跨档")
    if all(cross) or not any(cross):
        ok = (all(cross) == want_cross)
        return desc, ("建议1" if ok else "建议0") + "（先确认该金额是犯罪数额）"
    return desc, "取决于地区标准，需人工判断"


def injury_suggest(crime, cond, change):
    related = ["故意伤害", "寻衅滋事", "聚众斗殴", "非法拘禁", "交通肇事", "抢劫", "妨害公务"]
    if not any(r in crime for r in related):
        return "", "需人工判断"
    if cond.startswith("跨档"):
        return "轻伤→重伤通常改变法定刑幅度", "建议1（确认伤情系被害人损伤）"
    return "轻伤一级与二级通常同属一个法定刑幅度", "建议1（确认伤情系被害人损伤）"


def alcohol_suggest(crime, cond, change):
    if "危险驾驶" in crime:
        return "80mg/100ml 为醉驾入罪界限", "建议1"
    return "血液酒精含量并非该罪入罪要件", "建议0"


def context(text, change, elem):
    if elem == "血液酒精":
        m = re.search(r"\d+(?:\.\d+)?\s*(?:毫克|mg)\s*[／/]\s*100", text, re.I)
        key = m.group(0) if m else ""
    else:
        key = change.split(" -> ")[0].strip() if " -> " in change else ""
    if not key or key not in text:
        return "（未在案情中定位到，请查原文）"
    i = text.index(key)
    return text[max(0, i - 50): i] + "【" + key + "】" + text[i + len(key): i + len(key) + 50]


def main():
    queries = json.loads(C.QUERIES_FILE.read_text(encoding="utf-8"))
    ex = pd.read_csv(C.RESULT_DIR / "exp3c_examples.csv")
    ex["qid"] = ex["qid"].astype(str)
    ex = ex[ex["要素"] != "日期"].copy()

    ctxs, refs, sugs = [], [], []
    for r in ex.itertuples(index=False):
        crime, cond, change, elem = str(r[1]), str(r[3]), str(r[4]), str(r[2])
        text = queries.get(r[0], {}).get("text", "")
        ctxs.append(context(text, change, elem))
        if elem == "金额":
            ref, sug = amount_suggest(crime, cond, change)
        elif elem == "伤情":
            ref, sug = injury_suggest(crime, cond, change)
        else:
            ref, sug = alcohol_suggest(crime, cond, change)
        refs.append(ref)
        sugs.append(sug)

    ex["案情上下文"] = ctxs
    ex["参考档次判断"] = refs
    ex["建议"] = sugs
    ex["人工标注(1/0)"] = ""
    ex["备注"] = ""
    ex = ex.drop(columns=[c for c in ex.columns if "人工填" in c])
    ex = ex.sort_values(["要素", "罪名", "qid", "条件"])

    out = C.RESULT_DIR / "exp3c_annotate.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        ex.to_excel(w, index=False, sheet_name="标注")
        ws = w.sheets["标注"]
        widths = {"A": 8, "B": 22, "C": 8, "D": 12, "E": 28, "F": 70, "G": 34, "H": 30, "I": 12, "J": 20}
        for col, wd in widths.items():
            ws.column_dimensions[col].width = wd

    print(f"已生成 {out}，共 {len(ex)} 行")
    print("\n建议分布：")
    print(ex["建议"].str.extract(r"^(建议1|建议0|取决于地区标准|需人工判断)")[0]
          .value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
