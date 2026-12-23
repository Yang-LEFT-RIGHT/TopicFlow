"""全局配置。改这里就够了，不要散落在各个模块里。"""

import os

# ---------------- 路径
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 默认用 A 同学交付并转换后的真实语料；没有就退回示例
_A2000 = os.path.join(ROOT, "data", "a2000")
DATA_DIR = _A2000 if os.path.isdir(_A2000) else os.path.join(ROOT, "data", "samples")
OUT_DIR = os.path.join(ROOT, "out")
CACHE_DIR = os.path.join(ROOT, "cache", "llm")

# ---------------- 数据
DOCS_FILE = os.path.join(DATA_DIR, "docs.jsonl")
SEGS_FILE = os.path.join(DATA_DIR, "segments.jsonl")

# ---------------- 向量与聚类
EMBEDDER = "hashing"      # 主表用 hashing（实测优于 bge）；"st" 走真实 embedding
EMBED_DIM = 2048           # 哈希维度：512 对英文会造成严重碰撞
EMBED_MODEL = "BAAI/bge-base-en-v1.5"   # 本地已缓存；换 "BAAI/bge-m3" 则多语言（需联网约 2.3GB）
HF_OFFLINE = True          # True = 只用本地缓存，不联网（本机 huggingface.co 不通）
K_CANDIDATES = [10, 20, 30, 40]   # 真实维基上"主题"≈章节类型，K 需要几十
K_SAMPLE_MAX = 8000        # 选 K 时最多用多少片段（控制耗时）
SEED = 42
KMEANS_RESTARTS = 8        # 球面 k-means 的随机重启次数（选簇内相似度最高的）

# ---------------- 主题卡
N_SAMPLES_PER_CLUSTER = 5     # 每簇给 LLM 看几条代表片段
N_CANDIDATES = 20             # c-TF-IDF 候选词数

# ---------------- 打分
BETA = "auto"     # 打分的温度；"auto" = 按分数标准差自适应。太小会让后验趋于均匀、阶段被合并成一坨
HASH_ENSEMBLE_W = 0.2         # 叠加 hashing 余弦的权重（0=不加）
LAMBDA_HIT = 0.6              # 词命中率的权重（「汇率」）
# 真实片段长（p50≈386 字符），命中率常常接近 1，λ 必须比短文本时小很多，
# 否则等于给每个主题加同一个常数，信号变噪声。dev 上从 {0, 0.05, 0.1, 0.3} 里选。

# ---------------- 关键改进（dev=300 篇上调出来的，见 README「设计演进」）
CENTER_BY_DOC = True          # 片段向量减去篇内均值：去掉"这篇在讲谁"，留下"这一段在讲什么"
POS_PRIOR_GAMMA = 0.0         # 主题位置先验（History 在前、Reception 在后）的强度

# ---------------- 解码（后验轨迹 → 阶段）
DECODER = "dp"                # dp | runs（runs 是旧的 argmax+合并）
DP_PENALTY = 10.0             # 每多切一个阶段要付的代价
DP_ALPHA = 4.0                # 边界先验权重：跳跃越大，切一刀越便宜
BOUNDARY_PRIOR = "depth"      # raw | depth | block（dev 上 depth 最好）

# ---------------- 混合解码（LLM 零样本候选边界 + 我们的 DP 取舍）
# 候选边界来自 scripts/llm_zero_shot_seg.py；DP 只允许在这些位置切，
# 由主题后验 + 阶段代价决定保留/合并。dev 上 peff=2。
HYBRID_PEFF = 2.0

# ---------------- 阶段
MIN_DUR_RATIO = 0.15          # 最短驻留 = max(1, round(0.15 * 段数))
MERGE_JACCARD = 0.6           # 相邻阶段词集重叠超过它就合并
TOO_SHORT_CHARS = 200         # 阶段字符数低于此值不参与词变化统计

# ---------------- 关系
REL_MODE = "rule"              # rule（维基规则法）| llm（舆情实体法）| none
REL_MIN_SUPPORT = 1

# ---------------- LLM
LLM_BACKEND = "mock"          # mock | deepseek
LLM_MODEL = "deepseek-flash"   # ← 真实模型 id 若与此不同，只改这一行
LLM_BASE_URL = "https://api.deepseek.com"
LLM_TEMPERATURE = 0.0

# ---------------- 评测
BOUNDARY_TOL = 1              # 边界命中容差（段）
TEMPLATE_HEADING_RATIO = 0.05 # 出现率超过它就判为模板标题
TEMPLATE_MIN_DOCS = 30        # 文档数太少时不做模板判定（阈值没有统计意义）
N_BUCKETS = 5                 # 语料级聚合的相对位置分桶数
