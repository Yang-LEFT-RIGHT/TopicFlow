"""评测指标

全部零依赖手写，口径说明：
- Pk / WindowDiff：Koshorek et al. 2018 的用法，k = 真实边界数的一半
- 边界 F1：允许 ±tol 段误差
- ARI：调整兰德指数
- 标签匹配：主题名与章节标题的字符 bigram 包含度（真实实验里应换成 LLM 判定）
"""

import numpy as np

from .text import normalize, tokens


# ------------------------------------------------------------------ 边界
def _bools(positions, n):
    """把边界位置列表（1-based，表示"这一段的开头是新边界"）变成布尔数组。"""
    v = np.zeros(n, dtype=np.int8)
    for p in positions:
        if 1 <= p <= n:
            v[p - 1] = 1
    v[0] = 0  # 第 1 段前面不算边界
    return v


def boundary_f1(pred, gold, n_seg, tol=1):
    """pred / gold 都是 1-based 的边界位置列表。"""
    pred = [p for p in pred if 1 < p <= n_seg]
    gold = [p for p in gold if 1 < p <= n_seg]
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0

    used = set()
    tp = 0
    for g in gold:
        best, bestd = None, 10 ** 9
        for i, p in enumerate(pred):
            if i in used:
                continue
            d = abs(p - g)
            if d <= tol and d < bestd:
                best, bestd = i, d
        if best is not None:
            used.add(best)
            tp += 1

    prec = tp / len(pred)
    rec = tp / len(gold)
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def _window_k(gold_pos, n_seg):
    """Pk / WindowDiff 的窗口大小 k。

    标准定义（Pevzner & Hearst 2002）：**k = 平均金标段长的一半**。
        k = 0.5 × n_seg / 章节数
    不是"边界数的一半"。早期版本写成 G.sum()/2，k 偏小 → 窗口太窄 →
    边界很少同时落进窗口 → Pk 被低估（偏乐观）。这里改回标准口径。
    """
    n_sections = max(1, len([p for p in gold_pos if p > 1]) + 1)
    return max(1, int(round(0.5 * n_seg / n_sections)))


def pk(pred_pos, gold_pos, n_seg, k=None):
    """Pk：窗口内边界数目是否一致。越低越好，0 = 完全正确。"""
    P = _bools(pred_pos, n_seg)
    G = _bools(gold_pos, n_seg)
    if k is None:
        k = _window_k(gold_pos, n_seg)
    if n_seg <= k:
        return 0.0
    err = 0.0
    cnt = 0
    for i in range(0, n_seg - k):
        p = P[i : i + k + 1].sum()
        g = G[i : i + k + 1].sum()
        err += (p != g)
        cnt += 1
    return float(err / cnt) if cnt else 0.0


def windowdiff(pred_pos, gold_pos, n_seg, k=None):
    P = _bools(pred_pos, n_seg)
    G = _bools(gold_pos, n_seg)
    if k is None:
        k = _window_k(gold_pos, n_seg)
    if n_seg <= k:
        return 0.0
    err = 0.0
    cnt = 0
    for i in range(0, n_seg - k):
        p = P[i : i + k + 1].sum()
        g = G[i : i + k + 1].sum()
        err += abs(p - g)
        cnt += 1
    return float(err / cnt) if cnt else 0.0


def occupied_seg(pos, n_seg):
    """末尾虚拟边界（第 n_seg+1 段）也算一个边界。"""
    return pos if pos <= n_seg else n_seg


# ------------------------------------------------------------------ ARI
def ari(a, b):
    """调整兰德指数。输入两个等长的整型标签数组。"""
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

    def comb2(x):
        return x * (x - 1) / 2.0

    sum_ij = comb2(C).sum()
    sum_i = comb2(C.sum(axis=1)).sum()
    sum_j = comb2(C.sum(axis=0)).sum()
    total = comb2(n)
    if total == 0:
        return 1.0
    expected = sum_i * sum_j / total
    max_idx = 0.5 * (sum_i + sum_j)
    denom = max_idx - expected
    return 0.0 if denom == 0 else float((sum_ij - expected) / denom)


# ------------------------------------------------------------------ 标签匹配
def _bigrams(s):
    s = normalize(s)
    return [s[i : i + 2] for i in range(len(s) - 1)] if len(s) > 1 else ([s] if s else [])


def label_match(name, heading):
    """主题名与章节标题的包含度，取两个方向的较大值（≥0.5 视为匹配）。

    英文走**词级**（去停用词 + 轻量词干），中文走字符 bigram。
    不用纯字符 bigram 是因为英文里 "History" 和 "historiography" 会被误判成匹配，
    而 "Early life" vs "Family and childhood" 这种同义表达词级也匹配不上——
    后者正是实验里要交给 LLM judge 的部分（见 README 的评测说明）。
    """
    if _is_ascii(name) and _is_ascii(heading):
        A = set(tokens(name))
        B = set(tokens(heading))
    else:
        A, B = set(_bigrams(name)), set(_bigrams(heading))
    if not A or not B:
        return 0.0
    inter = len(A & B)
    return max(inter / len(A), inter / len(B))


def _is_ascii(s):
    return all(ord(c) < 128 for c in (s or ""))


# ------------------------------------------------------------------ 汇总
def doc_boundaries(stages):
    """阶段列表 -> 边界位置列表（每段开头，1-based）。"""
    return [s["start"] for s in stages if s["start"] > 1]


def gold_boundaries(gold_sections):
    return [g["start"] for g in gold_sections if g["start"] > 1]


def gold_partition(doc, n_seg):
    """把 gold_sections 展开成"每段属于哪一节"的标签数组。"""
    lab = np.zeros(n_seg, dtype=int)
    for i, g in enumerate(doc["gold_sections"]):
        for p in range(g["start"], g["end"] + 1):
            if 1 <= p <= n_seg:
                lab[p - 1] = i
    return lab
