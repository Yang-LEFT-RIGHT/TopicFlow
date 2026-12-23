"""文本处理：归一化、切词、命中率

设计原则
--------
1. 不引入第三方分词器/词干器。中文用「二元组 + 三元组」，英文用正则词 + 停用词 + 轻量词干。
   原因：分词器会把「术前告知」切碎，反而匹配不上主题卡上的词。
2. 命中率用**子串匹配**，不做词频统计（阶段太短，频率没有意义）。
"""

import re
import unicodedata

_CJK = r"\u4e00-\u9fff"
_ASCII_WORD = re.compile(r"[a-z][a-z0-9\-]{2,}")     # 至少 3 个字符，砍掉 a / is / of
_CJK_CHAR = re.compile(f"[{_CJK}]")

# 需要去掉的标点与符号（保留汉字和字母数字）
_PUNCT = re.compile(r"[^\w%s]+" % _CJK, flags=re.UNICODE)

# 英文停用词：只用最高频的一批，够把候选词里的 the/and/was 挡掉
EN_STOP = set("""
a an the and or but if while of to in on at by for with from into over under
is are was were be been being do does did done have has had having
this that these those it its they them their he she his her him we our you your
as than then so such not no nor only also very more most much many some any
can could may might must shall should will would
there here what which who whom whose when where why how
one two three first second new other same own just about above after again
against all am both each few further once out same too until up down
state states used using use based made make makes making
""".split())

_SUFFIXES = ("ingly", "edly", "ing", "ed", "ly", "es", "s")


def normalize(s: str) -> str:
    """统一大小写、去标点，供子串匹配使用。"""
    s = unicodedata.normalize("NFKC", s or "").lower()
    return _PUNCT.sub("", s)


def stem(word: str) -> str:
    """极轻量词干：只砍常见后缀，避免 over-stem（policy/police 那种悲剧）。

    目的只是把 criticized / criticize / criticizing 归成一个，不做完整 Porter。
    """
    w = word
    if len(w) <= 4:
        return w
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def tokens(s: str, drop_stop: bool = True, do_stem: bool = True) -> list:
    """切词：中文出二元组与三元组，英文出词干（**不含单字**）。

    例：「术后转入」-> ['术后','后转','转入','术后转','后转入']
    例："Criticized the policy" -> ['criticiz', 'policy']
    不含单字的原因：单字噪声太大，会把语义不同的片段拉到一起。
    """
    s = unicodedata.normalize("NFKC", s or "").lower()
    out = []

    # 英文/数字词
    for w in _ASCII_WORD.findall(s):
        if drop_stop and w in EN_STOP:
            continue
        out.append(stem(w) if do_stem else w)

    # 中文：只出二元组与三元组，不要单字
    for chunk in re.findall(f"[{_CJK}]+", s):
        out.extend(chunk[i : i + 2] for i in range(len(chunk) - 1))
        out.extend(chunk[i : i + 3] for i in range(len(chunk) - 2))

    return out


def hit_rate(text: str, words) -> float:
    """主题词命中率 = 命中的词数 / 词表大小。

    用子串匹配而不是分词匹配：词表一般只有 5-8 个词，子串足够稳，
    而且不会因为分词器把词切碎而漏掉。

    ⚠️ 长片段上这个值会饱和（一段 300 词几乎能命中所有主题词），
    所以打分时的权重 λ 必须随片段长度下调，见 config.LAMBDA_HIT。
    """
    if not words:
        return 0.0
    t = normalize(text)
    hit = sum(1 for w in words if _in(w, t))
    return hit / len(words)


def _in(w: str, t: str) -> bool:
    """判断词是否出现在文本里：英文用词干匹配，中文用子串。"""
    nw = normalize(w)
    if not nw:
        return False
    if nw in t:
        return True
    # 英文再做一次词干级匹配：card 上是 criticize，正文是 criticized
    if re.fullmatch(r"[a-z0-9\-]+", nw):
        st = stem(nw)
        if len(st) >= 4 and st in t:
            return True
    return False


def present_terms(text: str, words) -> list:
    """返回在这段文本中出现的词（用于阶段内的 0/1 标记）。"""
    t = normalize(text)
    return [w for w in words if _in(w, t)]


def contains(term: str, text: str) -> bool:
    """词是否出现在文本里（英文做词干级匹配）。"""
    return _in(term, normalize(text or ""))


def jaccard(a, b) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
