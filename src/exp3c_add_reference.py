# -*- coding: utf-8 -*-
"""
把 2026 年 9 月旧标注表里的判断作为“参考列”并入新的 exp3c_annotate.xlsx。

只在 qid、要素、条件、改动内容四项完全相同时才带入；“人工标注(1/0)”列保持空白，
必须由作者本人逐行核对后填写。旧表的人工标注与 AI 预标注完全一致，不能直接沿用。

用法：python src/exp3c_add_reference.py /path/to/old/exp3c_annotate.xlsx
"""
import sys

import pandas as pd

import config as C

KEY = ["qid", "要素", "条件", "改动内容"]


def main():
    old = pd.read_excel(sys.argv[1])
    new_path = C.RESULT_DIR / "exp3c_annotate.xlsx"
    new = pd.read_excel(new_path, sheet_name="标注")
    for df in (old, new):
        df["qid"] = df["qid"].astype(str)
    ref = old[KEY + ["人工标注(1/0)", "标注理由"]].rename(
        columns={"人工标注(1/0)": "旧版判断(仅参考)", "标注理由": "旧版理由(仅参考)"})
    out = new.merge(ref, on=KEY, how="left")
    out["人工标注(1/0)"] = ""
    with pd.ExcelWriter(new_path, engine="openpyxl") as w:
        out.to_excel(w, index=False, sheet_name="标注")
    hit = out["旧版判断(仅参考)"].notna().sum()
    print(f"新表 {len(out)} 行，其中 {hit} 行带入了旧版参考判断，{len(out) - hit} 行需全新判断")


if __name__ == "__main__":
    main()
