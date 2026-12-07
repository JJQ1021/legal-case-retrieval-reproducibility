#!/usr/bin/env bash
# 一键运行。实验四需要人工核查，脚本会在那里停下。
set -e

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export TOKENIZERS_PARALLELISM=false

echo "===== 0. 核对数据格式 ====="
python inspect_data.py

read -p "数据格式是否已确认无误？确认后按回车继续，否则 Ctrl+C 退出" _

echo "===== 1. 预处理 ====="
python data_prep.py

echo "===== 2. 建索引（最耗时，4090 约 30-60 分钟）====="
python build_index.py

echo "===== 3. 实验一：检索方法对比 ====="
python exp1_compare.py

echo "===== 4. 实验二：锚点分组 ====="
python exp2_anchor.py

echo "===== 5. 实验三：扰动测试 ====="
python exp3_perturb.py

echo "===== 6. 实验五：导出待标注案例 ====="
python exp5_export_cases.py

echo
echo "已完成实验一、二、三、五。"
echo "实验四需要先生成改写查询并人工核查："
echo "  python exp4_paraphrase.py step1"
echo "  # 人工填写 results/exp4_faithfulness_check.csv"
echo "  python exp4_paraphrase.py step2"
echo
echo "另需人工完成："
echo "  results/exp2_anchor_sample.csv  锚点抽取准确率核验"
echo "  results/exp5_cases_to_annotate.xlsx  遗漏原因标注"
