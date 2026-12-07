# -*- coding: utf-8 -*-
"""C3RD 单文件结构探查：打印顶层 5 个键、候选列表的字段，以及标注的存放方式。"""
import json
from pathlib import Path

import config as C

RAW = C.DATA_DIR / "C3RD"


def find_dir():
    for p in [RAW, *RAW.rglob("*")]:
        if p.is_dir() and (p / "0.json").exists():
            return p
    cands = sorted(RAW.rglob("0.json"))
    return cands[0].parent if cands else None


def brief(v, n=160):
    s = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
    return s[:n] + (" …" if len(s) > n else "")


def walk(obj, path="", depth=0):
    pad = "  " * depth
    if isinstance(obj, dict):
        print(f"{pad}{path} dict，键：{list(obj.keys())}")
        for k, v in obj.items():
            if isinstance(v, (dict, list)) and depth < 2:
                walk(v, f".{k}", depth + 1)
            else:
                print(f"{pad}  .{k}: {brief(v)}")
    elif isinstance(obj, list):
        print(f"{pad}{path} list，长度 {len(obj)}")
        if obj:
            print(f"{pad}  首元素类型 {type(obj[0]).__name__}")
            if isinstance(obj[0], (dict, list)) and depth < 2:
                walk(obj[0], "[0]", depth + 1)
            else:
                print(f"{pad}  [0]: {brief(obj[0])}")
            if len(obj) > 1:
                print(f"{pad}  [1]: {brief(obj[1], 100)}")


def main():
    d = find_dir()
    if d is None:
        print(f"未在 {RAW} 下找到 0.json，请检查解压位置")
        return
    files = sorted(d.glob("*.json"), key=lambda p: int(p.stem) if p.stem.isdigit() else 1 << 30)
    print(f"查询文件目录：{d}\n文件数：{len(files)}\n")

    obj = json.loads(files[0].read_text(encoding="utf-8"))
    print("===== 0.json 结构 =====")
    walk(obj, "根")

    # 统计候选数与标注分布
    print("\n===== 候选与标注 =====")
    import collections
    lens, labels = [], collections.Counter()
    for f in files[:30]:
        o = json.loads(f.read_text(encoding="utf-8"))
        for k, v in o.items():
            if isinstance(v, list) and len(v) > 10:
                lens.append((k, len(v)))
                for item in v[:200]:
                    if isinstance(item, dict):
                        for kk, vv in item.items():
                            if isinstance(vv, (int, float, str)) and str(vv) in "0123":
                                labels[(kk, str(vv))] += 1
    print("大列表字段与长度（前若干文件）：", collections.Counter(lens).most_common(5))
    print("可能的标注字段取值分布：", labels.most_common(12))

    # 其他目录下是否另有标注文件
    print("\n===== 其他文件 =====")
    for p in sorted(RAW.rglob("*")):
        if p.is_file() and p.parent != d:
            print("  ", p.relative_to(RAW), f"({p.stat().st_size} 字节)")


if __name__ == "__main__":
    main()
