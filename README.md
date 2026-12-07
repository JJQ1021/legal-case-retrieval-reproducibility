# Legal case retrieval reproducibility and audit

本仓库保存论文实验的原有代码与可公开数值结果，提供 Table 2／3 差异核查、表格生成和重新运行流程。原实验目录保持不变。

**当前状态：已复核归档汇总数字；尚未完成原实验端到端复现。** 原文件夹没有 LeCaRD 原始数据、`split.json`、逐查询排名、索引、模型快照或原环境锁文件。不能据此恢复原 Table 3 的全部 p 值和置信区间。

## 核查结论

Table 2 与 `archive/results/exp1_main.csv` 的 `mode=full`、`dense/bm25/rrf(dense+bm25)` 三行一致。Table 3 的九个点估计中八个按原文精度取整后仍不相符，仅混合−关键词的 NDCG 差值四舍五入后同为 0.014。准确差值与修改建议见 [核查报告](docs/audit_zh.md) 和 [英文替换文本](docs/manuscript_revisions.md)。

## 目录

| 路径 | 用途 |
|---|---|
| `archive/code/` | 两套原始脚本，逐字节保存 |
| `archive/results/` | 原汇总结果及不含案情文本的派生数值 |
| `provenance/archive_lineage.json` | 归档文件 SHA256 与原目录相对路径对应 |
| `src/` | 供新运行使用的代码；修改详见 `docs/changes.md` |
| `scripts/rebuild_tables.py` | 仅凭归档汇总生成描述性表格与差异清单 |
| `scripts/evaluate_saved_runs.py` | 对同一测试集生成两表、逐查询指标与九项检验 |
| `reports/archived/` | 本次从归档数字确定性生成的表格 |
| `docs/` | 核查、论文修改、数据来源、缺失材料和发布说明 |
| `tests/` | 指标、配对统计、输入一致性和表格集成测试 |

## 无需数据即可核对两表

Python 3.10 或以上，仅使用标准库：

```bash
python scripts/rebuild_tables.py
```

输出 `reports/archived/table2.csv`（Recall 为百分比）、`table3_descriptive.csv`（Recall 差为百分点）、`manuscript_discrepancies.csv`。这些不是新检索实验。不会从均值编造显著性检验。

## 环境

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python -m unittest discover -s tests -v
```

分析环境使用Python 3.11或以上；`requirements-analysis.txt` 锁定本次已验证的 NumPy 版本。完整检索另外安装与硬件相适配的 PyTorch，再安装 `requirements.txt`。检索依赖范围用于新运行，不代表原始环境；完整检索尚未在本机验证。新运行后保存 `python -m pip freeze > work/environment-freeze.txt`，记录模型本地快照 commit、设备和驱动信息。

## 获取数据与重新检索

从 [LeCaRD v1 作者仓库](https://github.com/myx666/LeCaRD) 自行取得数据，按 [数据说明](docs/data.md) 解压。这里不包含或重发原始查询、候选判决、标注文件或案情改写文本。LeCaRDv2 不能替代本实验的数据版本。

```bash
export LECARD_DIR=/absolute/path/to/LeCaRD/data
export BGE_M3_PATH=/absolute/path/to/pinned/bge-m3/snapshot
export USE_FP16=0
bash scripts/run_baseline.sh
```

脚本按预处理、BM25/BGE-M3 建索引、全文与事实字段检索、统一评估运行。请为每次实验选择新的 `LEGAL_IR_WORK` 与 `LEGAL_IR_RESULTS` 目录；建索引脚本会复用已有文件，修改数据或模型时必须使用空目录。默认目录为本仓库 `work/` 与 `results/`，不会覆盖 `archive/`。

统一评估使用同一 `split.test`、同一字段、同一相关性阈值，三种方法所有指标须有有限值。生成 Recall@10/30/100、指数增益 NDCG@30、双侧配对符号随机化（10,000次，plus-one p 值）、配对百分位 bootstrap 95% CI、每个字段九项比较的 Holm 校正。全文字段作为主分析，事实字段作为探索性分析；若两者均作验证性结论，应预先改为共同的18项校正族。CI 是逐比较区间，不是同时置信区间。

结果位于 `results/aligned_full` 与 `results/aligned_fact`。表2原始指标与表3的差使用比例单位，Recall 差乘100后才是百分点。所有比较均记录实际 n、种子、重采样次数、输入哈希及逐查询指标。

## 其他实验

原法律要素提取、扰动、阈值核验、措辞改写和遗漏案例导出脚本均已保存。它们属于历史实验实现，不能据目前材料完整复现所有论文表格：人工核验表、改写文本、原始检索排名与定性遗漏标注不全，辅助脚本间还存在 `runs_all_fact.json` 与 `runs_fact.json` 的接口差异。具体操作和缺口见 [其他实验](docs/other_experiments.md)。本仓库未调用收费改写服务，也未生成替代人工标注。

## 公开仓库

代码、归档数值、核查报告与英文修改文本见 [https://github.com/JJQ1021/legal-case-retrieval-reproducibility](https://github.com/JJQ1021/legal-case-retrieval-reproducibility)。原始LeCaRD数据不随仓库分发。历史推断统计仍受上文所列缺失材料限制。
