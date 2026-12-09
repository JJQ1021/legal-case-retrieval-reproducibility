# -*- coding: utf-8 -*-
"""
实验四（措辞改写）重跑所需的补充工具。exp4_paraphrase.py 本身不改动。

  python src/exp4_tools.py rebuild /path/old_exp4_check.xlsx
      从 2026 年 9 月的旧核查表恢复已生成的改写，写入 work/exp4_paraphrases.json，
      旧核查记录另存为 work/exp4_old_review.csv。之后运行 exp4_paraphrase.py step1，
      只会为缺少改写的查询调用 API，并重新生成核查表（新的 20% 随机抽样）。
  python src/exp4_tools.py add-ref
      把旧核查记录作为“仅参考”列并入新的 results/exp4_check.xlsx；“人工核查”列保持空白。
  python src/exp4_tools.py runs-all
      为全部查询生成原始查询的检索结果 work/runs_all_fact.json（step2 需要，原仓库缺少生成脚本）。
  python src/exp4_tools.py robust
      step2 完成后运行：表 7 的“前 30 名不同文书数”、仅一版检出比例、Holm 校正，
      以及控制文本相似度后的查询内分析（论文 4.5 节第二段；原仓库缺少生成脚本）。
"""
import json
import sys

import numpy as np
import pandas as pd

import config as C

MODE = "fact"
K = 30
STANCES = ["neutral1", "neutral2", "pros", "def"]
METHODS = ["bm25", "dense", "rrf(dense+bm25)"]
PARA_FILE = C.WORK_DIR / "exp4_paraphrases.json"
OLD_REVIEW = C.WORK_DIR / "exp4_old_review.csv"
CHECK_FILE = C.RESULT_DIR / "exp4_check.xlsx"
MANUAL = "人工核查(1忠实/0不忠实)"


def rebuild(old_path):
    if PARA_FILE.exists():
        raise SystemExit(f"{PARA_FILE} 已存在，为避免覆盖已停止。确需重建请先手动改名备份。")
    from search_runner import load_all
    queries, _, _ = load_all()
    old = pd.read_excel(old_path, sheet_name="核查", dtype=str, keep_default_na=False)
    old["qid"] = old["qid"].str.replace(r"\.0$", "", regex=True)
    paras = {}
    for r in old.itertuples(index=False):
        if r.qid in queries and r.版本 in STANCES and r.改写.strip():
            if r.原文.strip() != queries[r.qid]["text"].strip():
                print(f"  警告：qid {r.qid} 的原文与当前查询文本不一致，跳过")
                continue
            paras.setdefault(r.qid, {})[r.版本] = r.改写
    PARA_FILE.write_text(json.dumps(paras, ensure_ascii=False, indent=1), encoding="utf-8")
    old[["qid", "版本", "自动核查", "抽样", MANUAL, "备注"]].rename(
        columns={MANUAL: "旧版判断(仅参考)", "备注": "旧版备注(仅参考)",
                 "自动核查": "旧版自动核查", "抽样": "旧版抽样"}).to_csv(
        OLD_REVIEW, index=False, encoding="utf-8-sig")
    full = [q for q in paras if len(paras[q]) == 4]
    missing = sorted(set(queries) - set(full))
    print(f"恢复改写 {sum(len(v) for v in paras.values())} 条，覆盖 {len(full)} 个查询的全部四个版本")
    print(f"缺少改写的查询 {len(missing)} 个：{missing}")
    print(f"step1 将调用 API 生成 {sum(4 - len(paras.get(q, {})) for q in missing)} 条")


def add_ref():
    new = pd.read_excel(CHECK_FILE, sheet_name="核查", dtype=str, keep_default_na=False)
    ref = pd.read_csv(OLD_REVIEW, dtype=str, keep_default_na=False)
    out = new.merge(ref, on=["qid", "版本"], how="left")
    out[MANUAL] = ""
    with pd.ExcelWriter(CHECK_FILE, engine="openpyxl") as w:
        out.to_excel(w, index=False, sheet_name="核查")
        ws = w.sheets["核查"]
        for col, wd in zip("ABCDEFGHIJKLMN", [8, 10, 60, 60, 20, 6, 10, 14, 20, 14, 8, 12, 40]):
            ws.column_dimensions[col].width = wd
    need = out["需人工核查"] == "是"
    print(f"核查表 {len(out)} 条，需人工核查 {need.sum()} 条，"
          f"其中 {(need & (out['旧版判断(仅参考)'].fillna('') != '')).sum()} 条有旧版参考判断")


def runs_all():
    from search_runner import all_methods, load_all
    from tqdm import tqdm
    queries, _, _ = load_all()
    runs = {}
    for q in tqdm(sorted(queries), desc="原始查询检索"):
        r = all_methods(queries[q]["text"], MODE, alpha=0.5)
        runs[q] = {m: r[m] for m in METHODS}
    (C.WORK_DIR / f"runs_all_{MODE}.json").write_text(json.dumps(runs), encoding="utf-8")
    print(f"已写入 runs_all_{MODE}.json，{len(runs)} 个查询")


def tokjac(a, b):
    from retrievers import tokenize
    a, b = set(tokenize(a)), set(tokenize(b))
    return len(a & b) / len(a | b) if a | b else np.nan


def robust():
    import statsmodels.api as sm
    from inference import holm
    raw = pd.read_csv(C.RESULT_DIR / "exp4_raw.csv", dtype={"qid": str})
    od = pd.read_csv(C.RESULT_DIR / "exp4_only_one_side.csv", dtype={"qid": str})
    tests = pd.read_csv(C.RESULT_DIR / "exp4_tests.csv")
    paras = json.loads(PARA_FILE.read_text(encoding="utf-8"))
    lines = [f"可用查询 n = {raw.qid.nunique()}", ""]

    sim = {q: (tokjac(paras[q]["neutral1"], paras[q]["neutral2"]),
               tokjac(paras[q]["pros"], paras[q]["def"])) for q in raw.qid.unique()}
    sn, ss = np.array([v[0] for v in sim.values()]), np.array([v[1] for v in sim.values()])
    lines.append(f"词项相似度（jieba 分词后词集合 Jaccard）：中立两版 {sn.mean():.3f}，控辩两版 {ss.mean():.3f}")

    ov = tests[tests["检验"] == "控辩重合度−中立重合度"].copy()
    ov["p_holm"] = holm(ov["p"].tolist())
    lines += ["", "控辩重合度 − 中立重合度（Holm 校正，3 个检验）：",
              ov[["method", "n", "差值", "CI下", "CI上", "p", "p_holm"]].to_string(index=False), ""]

    lines.append("表 7：前 30 名中不同文书的平均篇数（由 Jaccard 换算：30 − 60J/(1+J)）")
    rows = []
    for m in METHODS:
        s = raw[raw.method == m].copy()
        diff = lambda j: (K - 2 * K * j / (1 + j)).mean()
        o = od[od.method == m]
        r_n = o["中立仅一版检出"].sum() / max(o["中立两版并集"].sum(), 1)
        r_s = o["仅一方检出"].sum() / max(o["控辩检出相关类案并集"].sum(), 1)
        lines.append(f"  {m:16s} 中立两版 {diff(s['J_中立1_中立2']):.1f}  控辩两版 {diff(s['J_控_辩']):.1f}  "
                     f"相关类案仅一版检出：中立 {r_n:.1%}  控辩 {r_s:.1%}")

        s["dJ"] = s["J_控_辩"] - s["J_中立1_中立2"]
        s["dS"] = [sim[q][1] - sim[q][0] for q in s.qid]
        fit = sm.OLS(s["dJ"], sm.add_constant(s[["dS"]])).fit(cov_type="HC3")
        ci = fit.conf_int()
        rows.append({"method": m, "未控制差值": s["dJ"].mean(),
                     "立场效应": fit.params["const"], "CI下": ci.loc["const", 0], "CI上": ci.loc["const", 1],
                     "p": fit.pvalues["const"], "文本相似度系数": fit.params["dS"],
                     "系数CI下": ci.loc["dS", 0], "系数CI上": ci.loc["dS", 1], "系数p": fit.pvalues["dS"]})
    rb = pd.DataFrame(rows)
    rb.to_csv(C.RESULT_DIR / "exp4_robust.csv", index=False, encoding="utf-8-sig")
    lines += ["", "查询内分析：ΔJ = a + b·ΔS（Δ = 控辩对 − 中立对；a 为控制文本相似度后的“立场效应”；HC3 标准误）",
              rb.round(4).to_string(index=False)]
    (C.RESULT_DIR / "exp4_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "rebuild":
        rebuild(sys.argv[2])
    else:
        {"add-ref": add_ref, "runs-all": runs_all, "robust": robust}[cmd]()
