"""主题卡：候选词生成 → 代表片段抽样 → 交给 LLM 起名分类 → 校验

两个关键设计：
1. **候选词由统计给出（c-TF-IDF），不由 LLM 凭空想**。
   LLM 只做「判断 + 归类」，这样词不会飘。
2. 每簇只给 LLM 看 5 条代表片段，但代表性由「候选词来自全簇统计」保证，
   不依赖那 5 条样本。这是文档里争论过的地方。
"""

import math
import re
from collections import Counter

import numpy as np

from .text import EN_STOP, normalize, stem

_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_ASCII = re.compile(r"[a-z][a-z0-9\-]{2,}")


# ------------------------------------------------------------------ 候选词
def _ngrams(text, nmin=2, nmax=4):
    """从一段文本抽 2-4 字的中文 n-gram，以及英文词。"""
    out = []
    s = text or ""
    for run in _CJK_RUN.findall(s):
        L = len(run)
        for n in range(nmin, nmax + 1):
            for i in range(L - n + 1):
                out.append(run[i : i + n])
    for w in _ASCII.findall(s.lower()):
        if w in EN_STOP:          # the / and / was 之类不能当候选
            continue
        out.append(stem(w))       # criticized -> criticiz，避免同词多形
    return out


def build_corpus_stats(texts, nmax=6):
    """语料级 df：某个 n-gram 出现在多少个片段里。"""
    df = Counter()
    for t in texts:
        df.update(set(_ngrams(t, 2, nmax)))
    return df


def cluster_candidates(texts, corpus_df, n_total, top_n=20, min_df=2, max_len=5,
                       min_coverage=0.03):
    """c-TF-IDF 式的簇内候选词。

    score = (簇内出现该词的片段比例) × log(总片段数 / 语料 df)

    两个关键过滤：
    1. **极大性（maximality）**：如果 t 加上左右任一相邻字后出现次数不变，
       说明 t 是从更长串里截出来的碎片（如「明处理依」来自「说明处理依据」），丢弃。
    2. 长度优先：长词覆盖短词。

    没有引入分词器。真实语料建议直接换 jieba/HanLP 的切词结果当候选。
    """
    tf = Counter()
    for t in texts:
        tf.update(set(_ngrams(t, 2, max_len)))

    scored = {}
    for term, c in tf.items():
        if len(term) < 2:
            continue
        d = corpus_df.get(term, 0)
        if d < min_df or d >= n_total:
            continue
        # 极大性检查
        if any(
            corpus_df.get(term + ch, 0) >= d or corpus_df.get(ch + term, 0) >= d
            for ch in _neighbor_chars(term, texts)
        ):
            continue
        tf_part = c / max(1, len(texts))
        if tf_part < min_coverage:
            # 覆盖度下限：只在极少数片段里出现的词是"稀有词"，不是"主题词"。
            # 不加这条，c-TF-IDF 会一路选中 great-grandfather / dextroamphetamine 这种词，
            # 主题变成冷僻词集合，命中率接近 0（这正是 Hoyle 2021 批评的失效模式）。
            continue
        idf = math.log((1 + n_total) / (1 + d))
        scored[term] = tf_part * idf

    # 按分数排序；只做"短词被长词覆盖"的剔除（中文 n-gram 用），不按长度优先
    ordered = sorted(scored.items(), key=lambda kv: -kv[1])
    keep = []
    for term, sc in ordered:
        if any(term != k and term in k for k in keep):
            continue
        keep.append(term)
        if len(keep) >= top_n:
            break

    return keep


def _neighbor_chars(term, texts, limit_chars=40):
    """收集该词在语料里左右相邻出现过的字（去重后最多 40 个）。"""
    chars = set()
    for t in texts:
        s = t or ""
        start = 0
        while True:
            i = s.find(term, start)
            if i < 0:
                break
            if i > 0:
                chars.add(s[i - 1])
            if i + len(term) < len(s):
                chars.add(s[i + len(term)])
            start = i + 1
            if len(chars) >= limit_chars:
                return chars
    return chars


# ------------------------------------------------------------------ 代表片段
def mmr_sample(seg_idx, emb, centroid, k=5, lam=0.5):
    """最大边际相关性抽样：既贴近质心，又互相不重复。"""
    if len(seg_idx) <= k:
        return list(seg_idx)

    sims = emb[seg_idx] @ centroid          # 与质心的相似度
    selected = []
    remaining = list(range(len(seg_idx)))

    while remaining and len(selected) < k:
        if not selected:
            pick = int(np.argmax(sims[remaining]))
        else:
            sel_sim = emb[[seg_idx[i] for i in selected]] @ emb[seg_idx].T  # k' × n
            redundancy = sel_sim.max(axis=0)
            score = lam * sims - (1 - lam) * redundancy
            pick = int(np.argmax(score[remaining]))
        selected.append(remaining.pop(pick))

    return [seg_idx[i] for i in selected]


# ------------------------------------------------------------------ 建卡
def build_cards(segments, assign, emb, centroids, llm, n_samples=5, n_cand=20,
                verbose=True):
    """对每个簇建一张卡。返回 (cards, corpus_stats)。"""
    texts = [s["text"] for s in segments]
    corpus_df = build_corpus_stats(texts)
    n_total = len(texts)

    k = centroids.shape[0]
    cards = []
    for cid in range(k):
        idx = [i for i, a in enumerate(assign) if a == cid]
        if not idx:
            continue

        cl_texts = [texts[i] for i in idx]
        cands = cluster_candidates(cl_texts, corpus_df, n_total, top_n=n_cand)
        pick = mmr_sample(idx, emb, centroids[cid], k=n_samples)

        # samples：给模型看的 5 条；pool：整簇，用于证据校验。
        # 关键：候选词来自整簇统计，如果只在 5 条样本里查证据，
        # 大簇（上千片段）几乎全部词都会被误杀。
        ctx = {
            "cluster_id": cid,
            "size": len(idx),
            "samples": [
                {"uid": segments[i].get("uid", str(segments[i]["seg_id"])), "text": segments[i]["text"]}
                for i in pick
            ],
            "pool": [
                {"uid": segments[i].get("uid", str(segments[i]["seg_id"])), "text": segments[i]["text"]}
                for i in idx
            ],
            "candidates": cands,
        }
        obj = llm.make_card(ctx)
        n_terms = sum(len(obj.get(f, [])) for f in
                      ("core", "entity", "stance", "action"))
        stats = obj.get("stats") or {"n_raw": n_terms, "n_kept": n_terms}
        card = {
            "topic_id": cid,
            "name": obj.get("name", "未命名"),
            "size": len(idx),
            "candidates": cands,
            "centroid": [round(float(x), 6) for x in centroids[cid]],
            "stats": stats,
            **{f: obj.get(f, []) for f in ("core", "entity", "stance", "action")},
        }
        cards.append(card)

        if verbose:
            nw = sum(len(card[f]) for f in ("core", "entity", "stance", "action"))
            print(f"  [card {cid}] {card['name']:<14s} size={len(idx):<4d} words={nw}")

    return cards, corpus_df


def card_terms(card):
    """把四类词拍平成一个列表，供命中率计算。"""
    out = []
    for f in ("core", "entity", "stance", "action"):
        for it in card.get(f, []):
            t = it.get("term", "")
            if t:
                out.append(t)
    return out


def ground_rate(card, uid2text):
    """接地率：卡里的词有多少比例真的能在它声明的片段里找到。

    uid2text: {uid: text} 或 [{"uid":..., "text":...}, ...]
    """
    total, ok = 0, 0
    by_id = uid2text if isinstance(uid2text, dict) else {
        s.get("uid", s.get("seg_id")): s["text"] for s in uid2text
    }
    for f in ("core", "entity", "stance", "action"):
        for it in card.get(f, []):
            total += 1
            term = normalize(it.get("term", ""))
            ev = it.get("evidence", [])
            if term and any(term in normalize(by_id.get(e, "")) for e in ev):
                ok += 1
    return ok / total if total else 0.0
