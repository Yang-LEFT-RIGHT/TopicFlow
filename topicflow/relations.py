"""关系抽取 v3：由主题卡的 facet 驱动

之前的版本把四类词拍平成词表，类型来自外部线索词表，结果 "order" 这种数学名词
被当成「处置」动词，抽出的边大多是误报。

现在的规则：
  1. **触发词**必须来自卡片本身：stance 类词 → 评价边，action 类词 → 处置边。
     这样类型天然带着该主题的语义，不依赖外部词表。
  2. **目标**必须是同一句里出现的**另一个主题**（按 entity/core 词定位）。
  3. **方向**：触发词属于谁，谁就是主体（source）。
  4. **证据**带 (doc_id, seg_id, 句子, 触发词, facet)，可点回原文。

外部线索词表降级为补充（仅在没有 facet 触发时启用，且要求同时命中两个主题）。
"""

import re

from .text import contains, normalize

# 仅当 facet 无触发时使用的补充线索词（英/中双语），且要求同句有另一个主题。
_CUES = {
    "批评": [r"\bcriticiz", r"\bcriticis", r"\baccus", r"\bcondemn", r"\bdenounc",
             r"\bblam", r"\bbacklash", r"\bcontrovers", r"\bdisput", r"\boppos"],
    "支持": [r"\bprais", r"\bendors", r"\bcommend", r"\bwelcom"],
    "回应": [r"\brespond", r"\breplied", r"\bdenied", r"\bdefend", r"\bstatement"],
    "对比": [r"\bin contrast", r"\bunlike\b", r"\bwhereas"],
    "归因": [r"\bled to", r"\bresulted in", r"\btriggered by"],
    "处置": [r"\binvestigated\b", r"\bundergoing\b", r"\bco-founded\b", r"\bcofounded\b"],
}
_CUES_ZH = {
    "批评": ["质疑", "批评", "指责", "反驳", "不满"],
    "支持": ["支持", "赞同", "力挺"],
    "回应": ["回应", "答复", "声明"],
    "对比": ["相比", "不同于"],
    "归因": ["引发", "导致"],
    "处置": ["责令", "整改", "追责"],
}
_COMPILED = {t: [re.compile(p) for p in pats] for t, pats in _CUES.items()}

_FACET_TYPE = {"stance": "评价", "action": "处置"}


def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text or "") if s.strip()]


def _cue_of(text):
    low = (text or "").lower()
    for rtype, pats in _COMPILED.items():
        for p in pats:
            m = p.search(low)
            if m:
                return rtype, m.group(0)
    t = normalize(text)
    for rtype, words in _CUES_ZH.items():
        for w in words:
            if normalize(w) in t:
                return rtype, w
    return None, None


def _facet_terms(card):
    return {f: [it["term"] for it in card.get(f, [])]
            for f in ("core", "entity", "stance", "action")}


def _first_pos(sent_low, terms):
    best = None
    for w in terms:
        wl = (w or "").lower().strip()
        if len(wl) < 3:
            continue
        i = sent_low.find(wl)
        if i >= 0 and (best is None or i < best):
            best = i
    return best


def extract(segments, post, cards, doc_slices, doc_ids, min_support=1, verbose=True):
    """返回边列表。每条边：
    {source, target, type, support, evidence:[uid], docs:[doc_id], span, trigger, facet}
    """
    facets = [_facet_terms(c) for c in cards]
    # 每个主题"被提到"的判定词：core + entity + stance + action
    all_terms = [[t for f in ("core", "entity", "stance", "action")
                  for t in facets[j][f]] for j in range(len(cards))]

    edges = {}

    def add(src, tgt, rtype, uid, doc_id, span, trigger, facet):
        if src == tgt:
            return
        key = (src, tgt, rtype)
        if key not in edges:
            edges[key] = {
                "source": int(src), "target": int(tgt), "type": rtype,
                "support": 0, "evidence": [], "docs": set(),
                "span": span[:220], "trigger": trigger, "facet": facet,
            }
        edges[key]["support"] += 1
        if len(edges[key]["evidence"]) < 5:
            edges[key]["evidence"].append(uid)
        edges[key]["docs"].add(doc_id)

    for doc_id, (s, e) in zip(doc_ids, doc_slices):
        for i in range(s, e):
            seg = segments[i]
            text = seg["text"]
            uid = seg.get("uid", f"{doc_id}#{i}")

            # 这一段提到了哪些主题
            mention = [j for j, ts in enumerate(all_terms)
                       if any(contains(t, text) for t in ts)]
            if len(mention) < 2:
                continue

            for sent in _sentences(text):
                low = sent.lower()
                # 同句里出现的主题 + 它们首次出现的位置
                pos = []
                for j in mention:
                    ft = facets[j]
                    p = _first_pos(low, ft["entity"] + ft["core"])
                    if p is not None:
                        pos.append((p, j))
                pos.sort()
                if len(pos) < 2:
                    continue
                mentioned_in_sent = [j for _, j in pos]

                fired = []
                # ---- 1) facet 触发（主路径）
                for j in mentioned_in_sent:
                    ft = facets[j]
                    for facet, ftype in _FACET_TYPE.items():
                        for term in ft[facet]:
                            if len(term) >= 4 and contains(term, sent):
                                fired.append((j, ftype, term, facet))
                # ---- 2) 外部线索词兜底（同一句至少两个主题才用）
                if not fired:
                    rtype, cue = _cue_of(sent)
                    if rtype:
                        # 主体 = 句中出现最早的主题；目标 = 另一个
                        fired.append((pos[0][1], rtype, cue, "cue"))

                for src, rtype, trigger, facet in fired:
                    tgts = [j for j in mentioned_in_sent if j != src]
                    if not tgts:
                        continue
                    # 目标取句中最早出现的那个
                    tgt = tgts[0]
                    add(src, tgt, rtype, uid, doc_id, sent, trigger, facet)

    out = [v for v in edges.values() if v["support"] >= min_support]
    for v in out:
        v["docs"] = sorted(v["docs"])
    out.sort(key=lambda x: -x["support"])
    if verbose:
        print(f"  [relation] 抽出 {len(out)} 条边")
    return out


def describe(edges, cards, limit=10):
    lines = []
    for e in edges[:limit]:
        a = cards[e["source"]]["name"]
        b = cards[e["target"]]["name"]
        lines.append(
            f"{a} --{e['type']}({e['support']}, 触发词={e.get('trigger','')})--> "
            f"{b}   证据: {e['evidence'][:3]}"
        )
    return lines
