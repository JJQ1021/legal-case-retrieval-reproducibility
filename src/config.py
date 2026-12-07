# -*- coding: utf-8 -*-
"""全局配置。所有脚本从这里读路径和超参数，不要在别处硬编码。"""

from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
WORK_DIR = Path(os.environ.get("LEGAL_IR_WORK", str(ROOT / "work")))
RESULT_DIR = Path(os.environ.get("LEGAL_IR_RESULTS", str(ROOT / "results")))
for _d in (DATA_DIR, WORK_DIR, RESULT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------- 原始数据路径 ----------------
# TODO-核对：下载 LeCaRD 后按实际目录修改
LECARD_DIR = Path(os.environ.get("LECARD_DIR", str(DATA_DIR / "LeCaRD")))
QUERY_FILE = LECARD_DIR / "query" / "query.json"
CANDIDATE_DIR = LECARD_DIR / "candidates"
LABEL_FILE = Path(os.environ.get("LECARD_LABEL_FILE", str(LECARD_DIR / "label" / "label_top30_dict.json")))

# ---------------- 预处理产物 ----------------
CORPUS_FILE = WORK_DIR / "corpus.jsonl"      # 统一文书库
CHUNK_FILE = WORK_DIR / "chunks.jsonl"       # 切块后的文本
QUERIES_FILE = WORK_DIR / "queries.json"
QRELS_FILE = WORK_DIR / "qrels.json"
SPLIT_FILE = WORK_DIR / "split.json"         # dev / test 查询划分

DENSE_EMB_FILE = WORK_DIR / "dense_emb.npy"
SPARSE_IDX_FILE = WORK_DIR / "sparse_index.pkl"
BM25_FILE = WORK_DIR / "bm25.pkl"

# ---------------- 模型 ----------------
# 用镜像站时保持这个名字，并先 export HF_ENDPOINT=https://hf-mirror.com
# 用 ModelScope 下载到本地时改成本地绝对路径
BGE_M3_PATH = os.environ.get("BGE_M3_PATH", "BAAI/bge-m3")
USE_FP16 = os.environ.get("USE_FP16", "0") == "1"
ENCODE_BATCH_SIZE = 16          # 显存不足就调小到 8 或 4

# ---------------- 切块 ----------------
CHUNK_SIZE = 500                # 字符数，中文按字符切比按 token 切好控制
CHUNK_OVERLAP = 100
MAX_CHUNKS_PER_DOC = 40         # 超长文书截断，避免个别文书占满显存

# 检索字段：full = 全文，fact = 只用"基本案情"部分
# 实验一会两种都跑，用于论证"检索哪个字段"本身是一个需要记载的选择
FIELD_MODES = ["full", "fact"]

# ---------------- 检索 ----------------
TOPK_RETURN = 100               # 每个查询返回多少篇文书
EVAL_KS = [10, 30, 100]         # 论文正文只报 Recall@10/30/100 和 NDCG@30
NDCG_K = 30

ALPHA_GRID = [round(x * 0.1, 1) for x in range(1, 10)]   # 0.1 ~ 0.9
RRF_K = 60

# 相关性阈值：LeCaRD 标注为 0-3 级，>= 2 视为相关（用于 Recall）
# TODO-核对：确认你拿到的版本标注等级范围
REL_THRESHOLD = 2

# ---------------- 划分与统计 ----------------
DEV_RATIO = 0.3                 # 30% 查询用于选 alpha，其余为 test
RANDOM_SEED = 42
N_PERMUTATION = 10000           # 配对随机化检验的重采样次数

# ---------------- 调试 ----------------
DEBUG = False
DEBUG_N_QUERIES = 10            # DEBUG=True 时只跑前 N 个查询
