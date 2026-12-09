"""Copy the outputs of a complete run into results/reference/ without case text.

Usage (from the repository root, after all experiments have finished):

    python scripts/export_reference_outputs.py \
        --results "$LEGAL_IR_RESULTS" --work "$LEGAL_IR_WORK" \
        --env-dir /path/to/env_files --model-revision /path/to/bge_m3_revision.txt

The destination directory is replaced. Verification worksheets are reduced to
identifiers, change descriptions, decisions and notes; columns holding query
text, rewritten text or case context are dropped. Review the free-text note
columns before publishing, because a reviewer may have quoted case text there.
"""
import argparse
import hashlib
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RESULT_FILES = [
    "exp1_main.csv", "exp1_candidate_only.csv", "exp1_alpha_dev.csv", "exp1_significance.csv",
    "exp2_anchor_groups.csv", "exp2_regression.txt", "exp2_gap_model.txt",
    "exp3c_raw.csv", "exp3c_final.csv", "exp3c_month_summary.csv", "exp3c_run_meta.json",
    "exp4_raw.csv", "exp4_tests.csv", "exp4_only_one_side.csv", "exp4_robust.csv", "exp4_summary.txt",
]
ALIGNED_FILES = ["table2.csv", "table3.csv", "per_query_metrics.csv", "evaluation_metadata.json"]
WORK_FILES = ["split.json", "preprocessing_audit.json"]
TEXT_MARKERS = ("原文", "改写", "上下文", "context", "text")


def strip_text_columns(df):
    keep = [c for c in df.columns if not any(m in str(c) for m in TEXT_MARKERS)]
    return df[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--env-dir", type=Path)
    ap.add_argument("--model-revision", type=Path)
    ap.add_argument("--dest", type=Path, default=ROOT / "results" / "reference")
    a = ap.parse_args()

    if a.dest.exists():
        shutil.rmtree(a.dest)
    a.dest.mkdir(parents=True)
    missing = []

    def copy(src, dst):
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        else:
            missing.append(str(src))

    for f in RESULT_FILES:
        copy(a.results / f, a.dest / f)
    for mode in ["full", "fact"]:
        for f in ALIGNED_FILES:
            copy(a.results / f"aligned_{mode}" / f, a.dest / f"aligned_{mode}" / f)
    for f in WORK_FILES:
        copy(a.work / f, a.dest / f)
    if a.env_dir:
        for f in ["env_python.txt", "env_pip_freeze.txt", "env_gpu.txt"]:
            copy(a.env_dir / f, a.dest / "environment" / f)
    if a.model_revision:
        copy(a.model_revision, a.dest / "environment" / "bge_m3_revision.txt")

    sheets = [("exp3c_annotate.xlsx", "标注", "exp3c_verification.csv"),
              ("exp4_check.xlsx", "核查", "exp4_verification.csv")]
    for src, sheet, out in sheets:
        p = a.results / src
        if not p.exists():
            missing.append(str(p))
            continue
        df = strip_text_columns(pd.read_excel(p, sheet_name=sheet, dtype=str, keep_default_na=False))
        df.to_csv(a.dest / out, index=False, encoding="utf-8-sig")
        print(f"{out}: kept columns {list(df.columns)}")

    files = sorted(p for p in a.dest.rglob("*") if p.is_file())
    with (a.dest / "SHA256SUMS").open("w", encoding="utf-8") as fh:
        for p in files:
            fh.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(a.dest).as_posix()}\n")
    print(f"Wrote {len(files)} files to {a.dest}")
    if missing:
        print("Missing (not exported):\n  " + "\n  ".join(missing))


if __name__ == "__main__":
    main()
