# -*- coding: utf-8 -*-
"""
第一步必跑。打印 LeCaRD 的真实目录结构与字段名。
不同版本字段不同，看完输出后再去改 data_prep.py 中标 TODO-核对 的地方。
"""
import json
from pathlib import Path

import config as C


def peek_json(path: Path, n=2):
    """兼容标准 JSON 与 JSON Lines 两种格式。"""
    text = path.read_text(encoding="utf-8").strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return obj[:n], "json-array"
        if isinstance(obj, dict):
            keys = list(obj.keys())[:n]
            return {k: obj[k] for k in keys}, "json-dict"
        return obj, "json-other"
    except json.JSONDecodeError:
        lines = [json.loads(l) for l in text.split("\n")[:n] if l.strip()]
        return lines, "jsonl"


def show(title, obj, maxlen=600):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
    s = json.dumps(obj, ensure_ascii=False, indent=2)
    print(s[:maxlen] + ("\n... (已截断)" if len(s) > maxlen else ""))


def main():
    print("数据根目录：", C.LECARD_DIR.resolve())
    if not C.LECARD_DIR.exists():
        print("目录不存在，请先下载数据集并检查 config.py 中的 LECARD_DIR")
        return

    print("\n【顶层目录】")
    for p in sorted(C.LECARD_DIR.iterdir()):
        print("  ", p.name, "(目录)" if p.is_dir() else f"({p.stat().st_size} 字节)")

    # 查询
    if C.QUERY_FILE.exists():
        obj, fmt = peek_json(C.QUERY_FILE)
        show(f"查询文件 {C.QUERY_FILE.name}  格式={fmt}", obj)
    else:
        print(f"\n未找到查询文件 {C.QUERY_FILE}，请在上面的目录列表中找到对应文件")

    # 候选文书
    if C.CANDIDATE_DIR.exists():
        subs = sorted([p for p in C.CANDIDATE_DIR.iterdir() if p.is_dir()])
        print(f"\n候选目录下共有 {len(subs)} 个子目录（应等于查询数）")
        if subs:
            files = sorted(subs[0].glob("*.json"))
            print(f"示例子目录 {subs[0].name} 下有 {len(files)} 个候选文书")
            if files:
                obj, fmt = peek_json(files[0], n=1)
                if isinstance(obj, list):
                    obj = obj[0]
                print("\n候选文书字段名：", list(obj.keys()) if isinstance(obj, dict) else type(obj))
                show(f"示例候选文书 {files[0].name}", obj, maxlen=1200)

    # 标注
    if C.LABEL_FILE.exists():
        obj, fmt = peek_json(C.LABEL_FILE)
        show(f"标注文件 {C.LABEL_FILE.name}  格式={fmt}", obj)
        # 统计相关性等级分布
        full = json.loads(C.LABEL_FILE.read_text(encoding="utf-8"))
        if isinstance(full, dict):
            levels = {}
            for _, d in full.items():
                if isinstance(d, dict):
                    for _, v in d.items():
                        levels[v] = levels.get(v, 0) + 1
            print("\n相关性等级分布：", dict(sorted(levels.items())))
            print("据此确认 config.REL_THRESHOLD 设置是否合理")


if __name__ == "__main__":
    main()
