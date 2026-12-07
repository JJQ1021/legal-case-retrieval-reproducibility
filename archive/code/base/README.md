# 智能类案检索的遗漏风险：实验代码

配套论文：类案检索中的技术偏差与程序规制（诉讼法学方向）

本项目不训练任何模型，只做检索与统计分析，单张 24GB 显卡即可跑完全部实验。

---

## 一、平台选择

### 1.1 算力

| 方案 | 配置 | 说明 |
|---|---|---|
| 本地显卡 | RTX 3090 / 4090（24GB） | 首选。BGE-M3 编码 10 万个文本块约需 30–60 分钟 |
| AutoDL | RTX 4090 实例 | 国内最常用，按小时计费，镜像选 PyTorch 2.x + CUDA 12.x |
| 阿里云 PAI-DSW / 腾讯云 GPU | A10 / V100 | 有学生优惠时性价比不错 |
| Featurize、揽睿星舟 | 4090 | 与 AutoDL 类似 |
| 纯 CPU | 32GB 内存 | 可行但很慢，BGE-M3 编码需 10 小时以上。只建议用于调试，把 `config.py` 里的 `DEBUG_N_QUERIES` 设小 |

**不建议用 Colab**：数据集和模型下载受限，会话易断，长时间编码任务不稳定。

### 1.2 模型与数据下载

国内网络访问 HuggingFace 不稳定，两种解决办法，任选其一：

方法一，使用镜像站（推荐）：

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

方法二，使用 ModelScope：

```bash
pip install modelscope
modelscope download --model BAAI/bge-m3 --local_dir ./models/bge-m3
```

然后把 `config.py` 里的 `BGE_M3_PATH` 改成本地路径。

### 1.3 数据集

LeCaRD 需要自行从官方仓库获取（GitHub 搜索 `myx666/LeCaRD`，v2 版本为 `THUIR/LeCaRDv2`）。**下载前请确认许可与使用条款，论文中要注明数据来源和版本。**

下载后目录结构大致如下（以 LeCaRD v1 为例，实际以你拿到的版本为准）：

```
data/LeCaRD/
├── query/query.json                  # 查询，每行一个 JSON
├── candidates/<ridx>/<docid>.json    # 候选文书
└── label/label_top30_dict.json       # 相关性标注
```

**重要**：不同版本的字段名可能不同，务必先运行 `python inspect_data.py` 打印真实结构，再按输出修改 `data_prep.py` 中标有 `# TODO-核对` 的部分。

---

## 二、环境搭建

```bash
conda create -n legal_ir python=3.10 -y
conda activate legal_ir

# 先装 PyTorch，按你的 CUDA 版本从官网选命令，例如：
pip install torch --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

---

## 三、运行顺序

```bash
# 0. 核对数据格式（必做）
python inspect_data.py

# 1. 预处理：建统一文书库、切块、划分 dev/test
python data_prep.py

# 2. 建索引：BM25 + BGE-M3 稠密/稀疏向量
python build_index.py

# 3. 实验一：检索方法对比（含 alpha 在 dev 上选择、配对检验）
python exp1_compare.py

# 4. 实验二：锚点分组分析
python exp2_anchor.py

# 5. 实验三：锚点扰动敏感性测试
python exp3_perturb.py

# 6. 实验四：表述差异测试（需先准备改写查询，见脚本内说明）
python exp4_paraphrase.py

# 7. 实验五：遗漏案例人工分析（导出待标注表格）
python exp5_export_cases.py
```

或直接 `bash run_all.sh`。

所有结果写入 `results/`，中间产物写入 `work/`。

---

## 四、结果文件对应论文哪一部分

| 结果文件 | 论文位置 |
|---|---|
| `results/exp1_main.csv`、`exp1_recall_curve.png` | 第二部分：遗漏是结构性的 |
| `results/exp1_significance.csv` | 附录：显著性检验 |
| `results/exp2_anchor_groups.csv` | 第二部分：遗漏不是随机的 |
| `results/exp3_perturbation.csv` | 第二、三部分：类案可能不"类" |
| `results/exp4_paraphrase.csv` | 第三、四部分：检索方法应当记载 |
| `results/exp5_cases_to_annotate.xlsx` | 第二部分：定性案例 |

---

## 五、写论文时必须交代的局限

1. 只覆盖刑事案件（LeCaRD 为刑事类案检索数据集），民事、行政案件结论未验证。
2. 查询数量有限（v1 约 107 个），统计功效不足，须报告置信区间。
3. 公开数据集与法院内部系统（如"库网融合"智能检索）在数据范围、模型、排序策略上均不相同，本实验只能说明**检索机制层面**的风险，不能用于评价任何具体平台。
4. 锚点抽取为规则方法，存在漏抽误抽，须报告人工核验准确率。
5. 实验四的改写查询由大模型生成，须报告人工核查的忠实度与剔除比例。
