"""基线方法

只放**不依赖我们方法**的对照，用来回答"0.32 到底算好算坏"。

1. TextTiling（Hearst 1997）—— 分段任务最经典的无监督基线。
   相邻窗口余弦相似度 → 谷底深度 → 阈值切分。不需要主题数 K。
2. TextTiling-oracle —— 同样打分，但强制给出金标的边界数量。
   这是"如果 TextTiling 也知道该切几刀"的强上界，用来分离开
   "打分好不好"和"数量定得准不准"两件事。
3. Random —— 随机位置切同样多的边界，下界。
4. SingleStage —— 整篇一个阶段，零信息对照。
5. PerDocKMeans —— 每篇文档内部聚类（oracle 节数），
   代表"不用全局主题、只看文档内差异"的一类做法。
"""

import numpy as np

from .cluster import kmeans_cosine


# ------------------------------------------------------------------ 工具
def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _smooth(scores, w=2):
    """小的移动平均，压掉单点噪声（TextTiling 原文也做）。"""
    if len(scores) <= 2 * w + 1:
        return scores
    k = np.ones(2 * w + 1) / (2 * w + 1)
    return np.convolve(scores, k, mode="same")


# ------------------------------------------------------------------ TextTiling
def _block_scores(X, s, e, w=3):
    """对 doc[s:e] 的每个候选边界 i（1..n-1）算左右窗口的平均向量余弦。"""
    n = e - s
    V = X[s:e]
    out = np.zeros(n, dtype=np.float32)
    for i in range(1, n):
        lo, hi = max(0, i - w), min(n, i + w)
        L = V[lo:i].mean(axis=0)
        R = V[i:hi].mean(axis=0)
        out[i] = float(_unit(L) @ _unit(R))
    return out


def _depth_scores(sim):
    """谷底深度：边界 i 的 (左峰 - 谷) + (右峰 - 谷)。

    左右峰用两侧各自的最高点（Hearst 1997 的常用简化）。文档通常 10–30 段，
    直接取两侧最大值，O(n²) 在 2000 篇上也就几秒。
    """
    n = len(sim)
    depth = np.zeros(n, dtype=np.float32)
    for i in range(1, n - 1):
        left = float(sim[: i + 1].max())
        right = float(sim[i:].max())
        depth[i] = (left - sim[i]) + (right - sim[i])
    return depth


def texttiling(X, doc_slices, threshold=None, w=3):
    """返回每篇的边界位置列表（1-based）。threshold=None 用均值-0.5σ。"""
    out = []
    for (s, e) in doc_slices:
        n = e - s
        if n <= 2:
            out.append([])
            continue
        sim = _smooth(_block_scores(X, s, e, w=w), w=1)
        depth = _depth_scores(sim)
        pos = depth[1:n]
        if threshold is None:
            thr = float(pos.mean() - 0.5 * pos.std()) if pos.std() > 0 else 1e9
        else:
            thr = threshold
        bounds = []
        for i in range(1, n - 1):
            if depth[i] > thr and depth[i] >= depth[i - 1] and depth[i] >= depth[i + 1]:
                bounds.append(i + 1)
        out.append(bounds)
    return out


def texttiling_oracle(X, doc_slices, gold_counts, w=3):
    """同 TextTiling 的打分，但每篇强制取金标数量的最高谷底。"""
    out = []
    for (s, e), m in zip(doc_slices, gold_counts):
        n = e - s
        if m <= 0 or n <= 2:
            out.append([])
            continue
        sim = _smooth(_block_scores(X, s, e, w=w), w=1)
        depth = _depth_scores(sim)
        order = sorted(range(1, n), key=lambda i: -depth[i])
        out.append(sorted(order[:m]))
    return out


# ------------------------------------------------------------------ 其它
def random_bounds(doc_slices, gold_counts, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for (s, e), m in zip(doc_slices, gold_counts):
        n = e - s
        if m <= 0 or n <= 2:
            out.append([])
            continue
        k = min(m, n - 1)
        out.append(sorted(rng.choice(np.arange(2, n + 1), size=k, replace=False).tolist()))
    return out


def single_stage(doc_slices):
    return [[] for _ in doc_slices]


def per_doc_kmeans(X, doc_slices, gold_counts, seed=0):
    """每篇内部聚类，K = 金标节数（oracle）。"""
    labels = np.zeros(len(X), dtype=int)
    out = []
    for (s, e), m in zip(doc_slices, gold_counts):
        n = e - s
        if m <= 1 or n <= 1:
            out.append([])
            labels[s:e] = 0
            continue
        k = min(m, n)
        assign, _ = kmeans_cosine(X[s:e], k, seed=seed)
        labels[s:e] = assign
        out.append([i + 1 for i in range(1, n) if assign[i] != assign[i - 1]])
    return out


# ------------------------------------------------------------------ 指标
def evaluate_boundaries(bounds_per_doc, docs, doc_ids, doc_slices, metrics):
    """把"每篇一组边界"换算成四项指标。"""
    f1s, pks, wds, aris = [], [], [], []
    for bounds, doc_id, (s, e) in zip(bounds_per_doc, doc_ids, doc_slices):
        d = docs[doc_id]
        n = e - s
        gold_b = metrics.gold_boundaries(d["gold_sections"])
        f1s.append(metrics.boundary_f1(bounds, gold_b, n))
        pks.append(metrics.pk(bounds, gold_b, n))
        wds.append(metrics.windowdiff(bounds, gold_b, n))

        # 由边界反推分区标签
        lab = np.zeros(n, dtype=int)
        cur = 0
        bs = set(bounds)
        for i in range(1, n):
            if i + 1 in bs:
                cur += 1
            lab[i] = cur
        aris.append(metrics.ari(lab, metrics.gold_partition(d, n)))
    return {
        "boundary_f1": round(float(np.mean(f1s)), 4),
        "pk": round(float(np.mean(pks)), 4),
        "windowdiff": round(float(np.mean(wds)), 4),
        "ari": round(float(np.mean(aris)), 4),
    }
