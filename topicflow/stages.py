"""阶段：把逐段概率变成「几段话」

三步：
1. 取最大 → run-length
2. 合并太短的 run（阈值按文档长度缩放）
3. 合并词集高度重叠的相邻 run

然后做「阶段内的词」——注意这里**不是**简单统计词频：
真实维基片段很长（p50≈386 字符），一个阶段约 300 词，主题卡上的 5-8 个词
几乎全都会出现，用「在/不在」会完全饱和（fading 永远是空的）。

所以改用**文档内 lift**：
    lift(w, 阶段) = (w 在本阶段的词频 / 本阶段总词数)
                  / (w 在全文的词频 / 全文总词数)

lift 高 = 这个词在本阶段特别突出。这是同一篇文档内的相对比较，
样本量足够（阶段 ~300 词 vs 全文 ~1000 词），也不受片段长度影响。
"""

import math
from collections import Counter

from .text import jaccard, present_terms, tokens

# lift 阈值：高于 HI 算"突出"，低于 LO 算"不突出"
LIFT_HI = 1.5
LIFT_LO = 1.0


def runs(labels):
    """[0,0,1,1,1,2] -> [{'start':1,'end':2,'label':0}, ...]（1-based 端点位）"""
    out = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            out.append({"start": start + 1, "end": i, "label": int(labels[start]),
                        "n": i - start})
            start = i
    return out


import math


def min_duration(n_seg, ratio):
    """最短驻留段数：按文档长度缩放。

    用 floor(x+0.5) 而不是内置 round：后者是银行家舍入，round(4.5)=4，
    会让「30 段 → 4」这种边界值不符合直觉。
    """
    return max(1, int(math.floor(ratio * n_seg + 0.5)))


def merge_short(stages, post, min_dur):
    """把短于 min_dur 的段合并到「证据更强的邻居」。

    post: 该文档的 [n_seg, K] 后验，用来判断并给谁。
    """
    stages = [dict(s) for s in stages]
    while len(stages) > 1:
        short = [i for i, s in enumerate(stages) if s["n"] < min_dur]
        if not short:
            break
        i = min(short, key=lambda x: (stages[x]["n"], x))
        st = stages[i]
        cand = {}
        if i > 0:
            nb = stages[i - 1]
            cand[i - 1] = float(post[st["start"] - 1 : st["end"], nb["label"]].mean())
        if i + 1 < len(stages):
            nb = stages[i + 1]
            cand[i + 1] = float(post[st["start"] - 1 : st["end"], nb["label"]].mean())
        tgt = max(cand, key=cand.get)
        a, b = (i, tgt) if i < tgt else (tgt, i)
        stages[a]["end"] = stages[b]["end"]
        stages[a]["n"] = stages[a]["end"] - stages[a]["start"] + 1
        del stages[b]
    return stages


def merge_by_words(stages, terms_by_label, thr=0.6):
    """相邻阶段词集高度重叠就合并（防止同一话题被切成两段）。"""
    stages = [dict(s) for s in stages]
    changed = True
    while changed and len(stages) > 1:
        changed = False
        for i in range(len(stages) - 1):
            a, b = stages[i], stages[i + 1]
            ta = terms_by_label.get(a["label"], [])
            tb = terms_by_label.get(b["label"], [])
            if a["label"] != b["label"] and jaccard(ta, tb) > thr:
                a["end"] = b["end"]
                a["n"] = a["end"] - a["start"] + 1
                del stages[i + 1]
                changed = True
                break
    return stages


def stage_terms(stages, seg_texts, terms_by_label, lift_hi=LIFT_HI):
    """给每个阶段算：在/不在、词频、以及相对全篇的 lift。"""
    # 每个阶段的词袋
    for st in stages:
        txt = " ".join(seg_texts[st["start"] - 1 : st["end"]])
        st["n_char"] = len(txt)
        st["_cnt"] = Counter(tokens(txt))
        st["_n"] = max(1, sum(st["_cnt"].values()))
        st["present"] = present_terms(txt, terms_by_label.get(st["label"], []))

    # 全篇词袋
    doc_cnt = Counter()
    for st in stages:
        doc_cnt.update(st["_cnt"])
    doc_n = max(1, sum(doc_cnt.values()))

    # lift
    for st in stages:
        lift = {}
        for term in terms_by_label.get(st["label"], []):
            c = st["_cnt"].get(term, 0)
            f = doc_cnt.get(term, 0)
            if c == 0 or f == 0:
                lift[term] = 0.0
            else:
                lift[term] = (c / st["_n"]) / (f / doc_n)
        st["lift"] = {t: round(v, 3) for t, v in lift.items()}
        # 本阶段"突出"的词，按 lift 降序，最多 8 个
        st["top_terms"] = [
            t for t, v in sorted(lift.items(), key=lambda kv: -kv[1]) if v >= lift_hi
        ][:8]
    return stages


def emerging_fading(stages, too_short_chars=200, lift_hi=LIFT_HI, lift_lo=LIFT_LO):
    """三类变化：新出现 / 消失 / 持续（基于 lift，不是 0/1）。

    - emerging：本阶段 lift ≥ HI，且此前所有阶段 lift < LO
    - fading  ：此前某阶段 lift ≥ HI，而本阶段 lift < LO
    """
    seen_hi = set()
    for st in stages:
        st["too_short"] = st.get("n_char", 0) < too_short_chars
        lift = st.get("lift", {})
        if st["too_short"]:
            st["emerging"], st["fading"] = [], []
            continue
        hi_now = {t for t, v in lift.items() if v >= lift_hi}
        st["emerging"] = sorted(hi_now - seen_hi)
        st["fading"] = sorted(t for t in seen_hi if lift.get(t, 0.0) < lift_lo)
        seen_hi |= hi_now
    return stages


def corpus_buckets(all_stages, n_buckets=5):
    """跨文档聚合：按累计字数把每篇分成 n 桶，统计每个词在各桶的 doc_ratio。

    用 top_terms（本文档内突出的词）而不是 present——长片段下 present 会饱和。
    """
    hit = [dict() for _ in range(n_buckets)]
    doc_total = [0] * n_buckets

    for doc_id, stages in all_stages.items():
        total = sum(max(1, s.get("n_char", 1)) for s in stages)
        acc = 0
        for st in stages:
            w = max(1, st.get("n_char", 1))
            mid = (acc + w / 2) / total
            b = min(n_buckets - 1, int(mid * n_buckets))
            acc += w
            doc_total[b] += 1
            for t in st.get("top_terms", []):
                hit[b][t] = hit[b].get(t, 0) + 1

    out = []
    for b in range(n_buckets):
        denom = max(1, doc_total[b])
        terms = sorted(
            ({"term": t, "doc_ratio": round(c / denom, 3)} for t, c in hit[b].items()),
            key=lambda x: -x["doc_ratio"],
        )[:15]
        out.append({"bucket": b + 1, "n_docs": doc_total[b], "terms": terms})
    return out
