"""聚类：球面 k-means（余弦距离）+ K 选择

为什么不用 AgglomerativeClustering：
- 真实语料有 3-4 万个片段，层次聚类是 O(n^3)，跑不动；
- k-means 是 O(n·k·d·iters)，几万片段也在秒级；
- 片段向量已 L2 归一化，用余弦 = 用点积，实现简单。

为什么零依赖：项目要能在只有 numpy 的环境里跑通。
"""

import numpy as np


def _normalize(m):
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


def _kmeans_once(X, k: int, seed: int, iters: int = 100, tol: float = 1e-4):
    """单次球面 k-means（k-means++ 初始化）。返回 (assign, C, objective)。"""
    n, d = X.shape
    rng = np.random.default_rng(seed)

    # k-means++ 初始化（用余弦距离）
    idx = [int(rng.integers(n))]
    for _ in range(1, k):
        sim = X @ X[idx].T                     # n × 已选中心数
        d2 = np.clip(1.0 - sim.max(axis=1), 0, None)
        s = d2.sum()
        if s <= 0:
            idx.append(int(rng.integers(n)))
        else:
            idx.append(int(rng.choice(n, p=d2 / s)))

    C = X[idx].copy()
    assign = np.full(n, -1)
    prev = None

    for _ in range(iters):
        sim = X @ C.T                          # n × k
        assign = sim.argmax(axis=1)

        # 更新中心
        newC = np.zeros_like(C)
        for j in range(k):
            m = assign == j
            if m.any():
                newC[j] = X[m].mean(axis=0)
            else:
                # 空簇：拉一个随机点当中心，避免塌缩
                newC[j] = X[int(rng.integers(n))]
        C = _normalize(newC)

        if prev is not None and (prev == assign).mean() > 1 - tol:
            break
        prev = assign.copy()

    # 最终再分配一次，保证与中心一致
    assign = (X @ C.T).argmax(axis=1)
    obj = float((X @ C.T)[np.arange(n), assign].mean())
    return assign, C, obj


def silhouette_cosine(X, assign):
    """平均轮廓系数（余弦距离）。样本大时抽样，避免 O(n^2)。"""
    X = _normalize(np.asarray(X, dtype=np.float32))
    n = len(X)
    labels = np.unique(assign)
    if len(labels) < 2 or n < 3:
        return -1.0

    if n > 2000:
        rng = np.random.default_rng(0)
        sub = rng.choice(n, 2000, replace=False)
        X, assign = X[sub], assign[sub]
        n = 2000

    D = 1.0 - X @ X.T
    np.fill_diagonal(D, 0.0)

    s = []
    for i in range(n):
        same = (assign == assign[i])
        same[i] = False
        if same.sum() == 0:
            continue
        a = D[i, same].mean()
        b = np.inf
        for lab in labels:
            if lab == assign[i]:
                continue
            other = assign == lab
            if other.sum() == 0:
                continue
            b = min(b, D[i, other].mean())
        if not np.isfinite(b):
            continue
        s.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)

    return float(np.mean(s)) if s else -1.0


def stability(X, k, seeds=(0, 1, 2)):
    """稳定性：不同随机种子得到的划分之间的一致性（平均 ARI）。

    小语料上轮廓系数会偏向"多分几类"，稳定性可以把这种虚高压下去。
    """
    assigns = [kmeans_cosine(X, k, seed=s)[0] for s in seeds]
    pairs = []
    for i in range(len(assigns)):
        for j in range(i + 1, len(assigns)):
            pairs.append(_ari(assigns[i], assigns[j]))
    return float(np.mean(pairs)) if pairs else 0.0


def _ari(a, b):
    """简易 ARI（避免 cluster 依赖 metrics，防止循环 import）。"""
    a = np.asarray(a)
    b = np.asarray(b)
    n = len(a)
    if n <= 1:
        return 1.0
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    C = np.zeros((len(ua), len(ub)))
    for x, y in zip(ia, ib):
        C[x, y] += 1

    def c2(x):
        return x * (x - 1) / 2.0

    s_ij = c2(C).sum()
    s_i = c2(C.sum(axis=1)).sum()
    s_j = c2(C.sum(axis=0)).sum()
    total = c2(n)
    if total == 0:
        return 1.0
    exp = s_i * s_j / total
    den = 0.5 * (s_i + s_j) - exp
    return 0.0 if den == 0 else float((s_ij - exp) / den)


def choose_k(X, ks, seed: int = 0, verbose: bool = True, use_stability: bool = True,
             max_sample: int = 8000):
    """在每个候选 K 上跑一遍，取综合分最高者。返回 (k, 明细)。

    综合分 = 0.5 × 归一化轮廓系数 + 0.5 × 归一化稳定性。
    只用轮廓系数时，小语料会系统性地偏向"多分几类"。
    """
    # 片段太多时抽样选 K，控制耗时（最终仍用全量跑聚类）
    if max_sample and len(X) > max_sample:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), max_sample, replace=False)
        Xk = X[idx]
        if verbose:
            print(f"  (选 K 用抽样：{max_sample}/{len(X)} 片段)")
    else:
        Xk = X

    rows = []
    for k in ks:
        assign, _ = kmeans_cosine(Xk, k, seed=seed)
        sil = silhouette_cosine(Xk, assign)
        stab = stability(Xk, k) if use_stability else 0.0
        rows.append({"k": k, "silhouette": round(sil, 4),
                     "stability": round(stab, 4)})

    if not rows:
        return ks[0], rows

    def _norm(key):
        vals = [r[key] for r in rows]
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-9:
            return [0.5] * len(vals)
        return [(v - lo) / (hi - lo) for v in vals]

    ns, nst = _norm("silhouette"), _norm("stability")
    for i, r in enumerate(rows):
        r["score"] = round(0.5 * ns[i] + 0.5 * nst[i], 4)
        if verbose:
            print(f"  K={r['k']:<4d} silhouette={r['silhouette']:+.4f} "
                  f"stability={r['stability']:.4f} score={r['score']:+.4f}")

    best = max(rows, key=lambda r: r["score"])
    return int(best["k"]), rows


def centroids_from_assign(X, assign, k):
    """按分配结果重算归一化质心。"""
    X = _normalize(np.asarray(X, dtype=np.float32))
    C = np.zeros((k, X.shape[1]), dtype=np.float32)
    for j in range(k):
        m = assign == j
        if m.any():
            C[j] = X[m].mean(axis=0)
        else:
            C[j] = 0.0
    return _normalize(C)


def kmeans_cosine(X, k: int, seed: int = 0, iters: int = 100, tol: float = 1e-4,
                  n_init: int = 1):
    """球面 k-means，支持多次随机重启并选「簇内平均余弦」最高的一次。

    重启是无监督的：只比较聚类自身的紧致度，不看任何金标。
    dev 上 8 次重启比单次：F1 0.637→0.639、Pk 0.460→0.455、WD 0.500→0.492、ARI 0.462→0.474。
    """
    X = _normalize(np.asarray(X, dtype=np.float32))
    n, d = X.shape
    k = max(1, min(k, n))
    best = None
    for r in range(max(1, n_init)):
        assign, C, obj = _kmeans_once(X, k, seed + r * 1009, iters, tol)
        if best is None or obj > best[0]:
            best = (obj, assign, C)
    _, assign, C = best
    return assign, C