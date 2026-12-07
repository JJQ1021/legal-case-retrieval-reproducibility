# 其他实验与缺失材料

| 实验 | 已保存的代码与数值 | 重现仍需要 |
|---|---|---|
| 法律要素密度 | `anchors.py`、`exp2_anchor.py`、分组CSV、回归日志 | 原queries、排名、划分；旧日志n=102而保存脚本读取test集，需核实运行版本 |
| 普通扰动 | `exp3_perturb.py`、汇总指标 | 原文本、排名；含原文CSV未发布 |
| 配对阈值 | `exp3c_recompute.py`、raw/final CSV；人工核验150行均已填写，提取为 `exp3c_verified_labels.csv`，保留18对 | 原案情及运行排名；工作簿的文本未发布，人工决策已保存，不能用Claude初步标注替代 |
| 表述改写 | `project_test/exp4_paraphrase.py` 原版及src副本、297行数值、检验CSV；408行工作簿的89项人工决策已提取为 `exp4_verification_flags.csv` | 原 `runs_all_fact.json`、服务模型快照；改写工作簿可在本机恢复文本，但不随公开包分发 |
| 遗漏分类 | `exp5_export_cases.py`；现存工作簿每方法50例，但原因列与标注人列均空白 | 最终48+49样本、排除依据与最终类别表；根目录error_cases与LoCoMo同处，不据文件名认定为本论文样本 |

`exp4_raw.csv` 包含99个query × 3方法，不能替代Table 2/3的逐查询结果。表述实验源代码使用fact字段，不能混入全文主结果。

生成这些实验的新运行时，先明确使用test还是all查询，并另存版本、实际ID与人工决策。`src/exp4_paraphrase.py step1` 会调用外部服务，生成内容与原实验不相同；本次未运行。其step2依赖旧的 `runs_all_fact.json`，保存的exp1脚本仅输出 `runs_fact.json`，不能直接串成无人工步骤的一键流程。

本仓库的完整自动流程覆盖检索基线与Table 2/3的统一评估；其他实验提供历史代码与已有数值，未宣称Table 2–10均已端到端复现。
