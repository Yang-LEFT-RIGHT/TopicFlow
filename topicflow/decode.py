"""把「有序主题后验轨迹」解码成「阶段」的两种方式

(a) runs + merge（基线解码器）：取后验 argmax，合并过短的 run。
(b) DP 分段（本文用）：把轨迹做**分段常数逼近**——每段选一个主题，
    最大化对数后验之和，并减一个「每多切一刀」的代价（penalty）。

DP 的目标：
    score(i) = max_{k<i} [ score(k) + max_c Σ_{t=k..i-1} log P(c|t) - penalty_t ]

`penalty_t = penalty - alpha * d[t]`，其中 `d[t]` 是 t-1 与 t 两段的语义跳跃
（1 - cos）。这就是把「相邻片段像不像」作为边界先验，和主题后验结合：
主题轨迹给出"讲了什么"，跳跃给出"在哪里换"。
"""

import numpy as np

from .baselines import _block_scores, _depth_scores, _smooth


def boundary_prior(X, s, e, mode="raw"):
    """边界先验 d[i]：在 i 处切一刀的「便宜程度」，越大越该切。

    mode="raw"  : 1 - cos(相邻两段)
    mode="depth": TextTiling 的谷底深度（窗口相似度的下降），按篇归一到 [0,1]
    mode="block": 左右窗口（w=2）平均向量的下降

    实测（dev，K=60，λ=0.3）：depth 最好（ARI 0.407 / F1 0.534），
    比 raw（0.400 / 0.531）稳定；block 与 raw 接近。
    """
    n = e - s
    if n <= 2:
        return np.zeros(n)
    if mode == "depth":
        sim = _smooth(_block_scores(X, s, e, w=3), w=1)
        dep = _depth_scores(sim).astype(np.float64)
        m = dep.max()
        return dep / m if m > 0 else dep
    v = X[s:e]
    d = np.zeros(n)
    if mode == "block":
        w = 2
        for i in range(1, n):
            lo, hi = max(0, i - w), min(n, i + w)
            L = v[lo:i].mean(axis=0)
            R = v[i:hi].mean(axis=0)
            d[i] = max(0.0, 1.0 - float(L @ R))
        return d
    for i in range(1, n):
        d[i] = 1.0 - float(v[i - 1] @ v[i])
    return d


def doc_dissimilarity(X, s, e):
    """相邻片段的语义跳跃 d[i] = 1 - cos(seg[i-1], seg[i])；d[0] = 0。"""
    return boundary_prior(X, s, e, mode="raw")


def dp_segment(logp, d=None, penalty=10.0, alpha=0.0):
    """DP 分段。返回 [(start0, end0, label), ...]（0-based 闭区间）。

    logp: [n, K] 对数后验
    d:    [n] 相邻跳跃（alpha=0 时不使用）
    """
    n, K = logp.shape
    if d is None:
        d = np.zeros(n)
    cum = np.zeros((n + 1, K))
    cum[1:] = np.cumsum(logp, axis=0)

    dp = np.full(n + 1, -1e18)
    dp[0] = 0.0                     # ← 必须初始化，否则永远只切 1 段（踩过这个坑）
    prev = np.zeros(n + 1, dtype=int)
    best_label = np.zeros(n + 1, dtype=int)

    for i in range(1, n + 1):
        best, bk, bc = -1e18, 0, 0
        for k in range(0, i):
            span = cum[i] - cum[k]
            c = int(span.argmax())
            val = dp[k] + span[c] - (penalty - alpha * d[k])
            if val > best:
                best, bk, bc = val, k, c
        dp[i] = best
        prev[i] = bk
        best_label[i] = bc

    segs = []
    i = n
    while i > 0:
        k = prev[i]
        segs.append((int(k), int(i - 1), int(best_label[i])))
        i = k
    return list(reversed(segs))


def decode_doc(post, X, s, e, penalty=10.0, alpha=0.0, prior="raw"):
    logp = np.log(np.clip(post[s:e], 1e-12, 1.0))
    d = boundary_prior(X, s, e, mode=prior)
    return dp_segment(logp, d, penalty=penalty, alpha=alpha)


def stage_ids_from_segments(segs, n):
    """分段评测用连续阶段编号。同一主题再次出现时，仍是新的阶段。"""
    lab = np.zeros(n, dtype=int)
    for i, (a, b, _topic_id) in enumerate(segs):
        lab[a:b + 1] = i
    return lab


def labels_from_segments(segs, n):
    """[(start0, end0, label)] -> 逐单元主题编号，允许跨阶段复用。"""
    lab = np.zeros(n, dtype=int)
    for a, b, c in segs:
        lab[a:b + 1] = c
    return lab
