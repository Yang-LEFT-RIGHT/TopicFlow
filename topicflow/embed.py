"""向量化

两种后端：
1. HashingEmbedder（默认）：哈希 + TF-IDF 加权，零依赖、完全确定。
   适合示例数据，也适合「先跑通流程」。
2. SentenceTransformerEmbedder（可选）：装了 sentence-transformers 才可用，
   真实维基语料应当用这个（bge-m3 / paraphrase-multilingual）。

对外统一接口：fit(texts) / transform(texts) -> np.ndarray，行已 L2 归一化。
"""

import os
import zlib

import numpy as np

from .text import tokens


def _hash(token: str, dim: int) -> int:
    # 用 crc32 而不是内置 hash：后者对字符串是随机化的，跨进程不可复现
    return zlib.crc32(token.encode("utf-8")) % dim


class HashingEmbedder:
    name = "hashing-tfidf"

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.idf = np.ones(dim, dtype=np.float32)
        self._fitted = False

    def _raw(self, texts):
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokens(t):
                m[i, _hash(tok, self.dim)] += 1.0
        return m

    def fit(self, texts):
        m = self._raw(texts)
        df = (m > 0).sum(axis=0)
        n = max(1, len(texts))
        # 平滑 idf：log((1+n)/(1+df)) + 1
        self.idf = (np.log((1.0 + n) / (1.0 + df)) + 1.0).astype(np.float32)
        self._fitted = True
        return self

    def transform(self, texts):
        if not self._fitted:
            self.fit(texts)
        m = self._raw(texts) * self.idf
        # sublinear tf
        m = np.sign(m) * np.log1p(np.abs(m))
        norm = np.linalg.norm(m, axis=1, keepdims=True)
        norm[norm == 0] = 1.0
        return (m / norm).astype(np.float32)

    def fit_transform(self, texts):
        return self.fit(texts).transform(texts)


class SentenceTransformerEmbedder:
    """可选后端。没装库时构造会抛 ImportError，由调用方回退。"""

    name = "sentence-transformers"

    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5", offline: bool = False):
        # 离线模式：只用 ~/.cache/huggingface 里已有的模型，不发起网络请求。
        # 本机 huggingface.co 不通（WinError 10060），必须走这条。
        if offline:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer  # 延迟导入

        self.model = SentenceTransformer(model_name, device="cpu")
        self.model_name = model_name
        self.mean = None
        try:
            self.dim = int(self.model.get_embedding_dimension())
        except AttributeError:      # 老版本
            self.dim = int(self.model.get_sentence_embedding_dimension())

    @staticmethod
    def _norm(m):
        n = np.linalg.norm(m, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return (m / n).astype(np.float32)

    def _encode(self, texts):
        return np.asarray(
            self.model.encode(
                texts, batch_size=32, normalize_embeddings=False,
                show_progress_bar=False, convert_to_numpy=True,
            ),
            dtype=np.float32,
        )

    def fit(self, texts):
        if self.mean is None:
            self.mean = self._encode(texts).mean(axis=0, keepdims=True)
        return self

    def transform(self, texts):
        v = self._encode(texts)
        if self.mean is not None:
            v = v - self.mean          # 去均值：修各向异性
        return self._norm(v)

    def fit_transform(self, texts):
        """编码 → 去均值 → 归一化。

        为什么必须去均值：bge 这类模型的所有向量挤在一个窄锥里
        （实测两两余弦普遍 0.5 左右，真实差异只有 ±0.05），
        直接做余弦聚类等于聚成一坨，阶段切不出来（实测 ARI 0.018）。
        减去语料均值后，余弦才等价于"相关性"，差异才显出来。
        """
        v = self._encode(texts)
        self.mean = v.mean(axis=0, keepdims=True)
        return self._norm(v - self.mean)


def build_embedder(kind: str = "hashing", dim: int = 2048,
                   model_name: str = "BAAI/bge-base-en-v1.5", offline: bool = False):
    if kind == "hashing":
        return HashingEmbedder(dim=dim)
    if kind in ("st", "sentence-transformers", "bge"):
        try:
            return SentenceTransformerEmbedder(model_name, offline=offline)
        except Exception as e:  # noqa: BLE001
            print(f"[embed] 无法加载 sentence-transformers（{e}），回退到 hashing")
            return HashingEmbedder(dim=dim)
    raise ValueError(f"未知的 embedder: {kind}")
