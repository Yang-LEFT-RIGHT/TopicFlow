"""打分与平滑

score = cos(片段向量, 主题质心) + λ × 命中率
        │                         │
        └ 语义像不像              └ 字面对不对（子串匹配）

λ 是「汇率」：把命中率折算成余弦单位。
λ=0.3 的含义是「词能补刀，不能翻盘」：一个词值 0.06 分，
能翻转 0.05 以内的接近差距，翻不动 0.15 以上的明显差距。
"""

import numpy as np

from .text import hit_rate


def score_matrix(emb, centroids, segments, cards, lam=0.3, verbose=True):
    """返回 [n_seg, K] 的分数矩阵（未归一化）。"""
    sim = emb @ centroids.T                      # 余弦（向量已归一化）
    n, k = sim.shape
    hit = np.zeros((n, k), dtype=np.float32)
    for cid, card in enumerate(cards):
        if cid >= k:
            break
        words = _terms(card)
        if not words:
            continue
        for i, s in enumerate(segments):
            hit[i, cid] = hit_rate(s["text"], words)
    score = sim + lam * hit
    if verbose:
        print(f"  [score] shape={score.shape}  cos均值={sim.mean():.3f}  "
              f"命中均值={hit.mean():.3f}")
    return score.astype(np.float32)


def _terms(card):
    out = []
    for f in ("core", "entity", "stance", "action"):
        for it in card.get(f, []):
            t = it.get("term")
            if t:
                out.append(t)
    return out


# ------------------------------------------------------------------ 转移矩阵
def estimate_transition(assign, doc_slices, k, mode="pooled", alpha=0.5):
    """估计转移矩阵 P(i -> j)。

    mode="pooled"（默认）：只估一个「换话题的概率」p，对角 1-p，其余均匀分。
        好处：参数少，在小语料上稳定；坏处：忽略"哪些话题常接哪些话题"。
        这个 p 同时就是几何驻留时长的参数（p 越小，话题越粘）。

    mode="per-state"：逐状态统计。语料越大越准，小语料会过拟合
        （实测：8 段的文档会被压成一整块，ARIA 从 0.82 掉到 0.49）。

    doc_slices: [(start, end), ...] 每个文档在扁平数组里的区间。
    """
    if mode == "pooled":
        n_pairs, n_change = 0, 0
        for (s, e) in doc_slices:
            seq = assign[s:e]
            for a, b in zip(seq[:-1], seq[1:]):
                n_pairs += 1
                n_change += int(a != b)
        p = (n_change / n_pairs) if n_pairs else 0.3
        p = float(np.clip(p, 0.02, 0.98))
        T = np.full((k, k), p / max(1, k - 1), dtype=np.float64)
        np.fill_diagonal(T, 1.0 - p)
        return T.astype(np.float32)

    C = np.zeros((k, k), dtype=np.float64)
    for (s, e) in doc_slices:
        seq = assign[s:e]
        for a, b in zip(seq[:-1], seq[1:]):
            C[a, b] += 1
    C += alpha
    C /= C.sum(axis=1, keepdims=True)
    return C.astype(np.float32)


# ------------------------------------------------------------------ 前向-后向
def _log_softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def forward_backward(score, T, doc_slices, beta=1.0):
    """对每篇文档做前向-后向，返回后验概率 [n_seg, K]。

    score: [n_seg, K] 原始分数
    T:     [K, K] 转移矩阵
    beta:  温度，越大越信任分数
    """
    n, k = score.shape
    logT = np.log(np.maximum(T, 1e-12))
    post = np.zeros((n, k), dtype=np.float32)

    for (s, e) in doc_slices:
        logp = _log_softmax(beta * score[s:e])      # [m, K]

        # 前向
        alpha = np.zeros_like(logp)
        alpha[0] = logp[0]
        for t in range(1, e - s):
            alpha[t] = logp[t] + _logsumexp(alpha[t - 1][:, None] + logT, axis=0)

        # 后向
        bwd = np.zeros_like(logp)
        for t in range(e - s - 2, -1, -1):
            bwd[t] = _logsumexp(logT + (logp[t + 1] + bwd[t + 1])[None, :], axis=1)

        g = alpha + bwd
        g = np.exp(g - g.max(axis=1, keepdims=True))
        g /= g.sum(axis=1, keepdims=True)
        post[s:e] = g.astype(np.float32)

    return post


def _logsumexp(a, axis):
    m = a.max(axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def hard_assign(score):
    return score.argmax(axis=1)
