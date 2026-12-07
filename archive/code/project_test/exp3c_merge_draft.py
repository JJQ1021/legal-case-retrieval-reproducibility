# -*- coding: utf-8 -*-
"""
把初步标注 results/exp3c_draft_labels.csv 合并进 results/exp3c_annotate.xlsx。
  - 初步标注为 1 或 0 的行：预填到"人工标注(1/0)"列，你复核后可直接修改；
  - 初步标注为"待定"的行：留空，需要你结合案情上下文判断。
待定行排在表格最前面，方便优先处理。
"""
import pandas as pd

import config as C

draft = pd.read_csv(C.RESULT_DIR / "exp3c_draft_labels.csv", dtype=str, keep_default_na=False)
anno_path = C.RESULT_DIR / "exp3c_annotate.xlsx"
an = pd.read_excel(anno_path, sheet_name="标注", dtype=str, keep_default_na=False)

key = ["qid", "要素", "条件"]
an = an.drop(columns=[c for c in ("初步标注(Claude)", "标注理由") if c in an.columns])
an = an.merge(draft[key + ["初步标注(Claude)", "标注理由"]], on=key, how="left")

lab = (an["初步标注(Claude)"].fillna("").astype(str).str.strip()
       .str.replace(r"\.0$", "", regex=True))
an["初步标注(Claude)"] = lab
missing = an["标注理由"].isna().sum() if "标注理由" in an else len(an)
if missing:
    print(f"警告：有 {missing} 行未能与初步标注对上，请检查 qid / 要素 / 条件 是否一致")
an["人工标注(1/0)"] = lab.where(lab.isin(["1", "0"]), "")
an["_order"] = (lab == "待定").map({True: 0, False: 1})
an = an.sort_values(["_order", "要素", "罪名", "qid", "条件"]).drop(columns="_order")

cols = ["qid", "罪名", "要素", "条件", "改动内容", "案情上下文",
        "初步标注(Claude)", "标注理由", "人工标注(1/0)", "备注"]
an = an[[c for c in cols if c in an.columns]]

with pd.ExcelWriter(anno_path, engine="openpyxl") as w:
    an.to_excel(w, index=False, sheet_name="标注")
    ws = w.sheets["标注"]
    for col, wd in zip("ABCDEFGHIJ", [8, 22, 8, 12, 26, 70, 12, 46, 12, 24]):
        ws.column_dimensions[col].width = wd

n_pending = (lab == "待定").sum()
print(f"已合并到 {anno_path}")
print(f"预填 {(lab.isin(['1', '0'])).sum()} 行，待你判断 {n_pending} 行（已排在表格最前面）")
