"""LLM 客户端

两个后端共用同一个接口 `make_card(ctx) -> dict`：
  - MockClient      : 纯启发式，不联网，用于离线跑通 / 单元测试
  - DeepSeekClient  : 调 DeepSeek，带磁盘缓存与证据校验

ctx 结构（由 cards.py 组装）：
{
  "cluster_id": 3,
  "size": 213,                  # 该簇共有多少片段
  "samples": [{"uid": "d3#5", "text": "..."} ...],   # 5 条代表片段（uid 全局唯一）
  "candidates": ["术后", "ICU", ...]               # c-TF-IDF 候选词（可空）
}

返回：
{
  "name": "入院与手术",
  "core":   [{"term": "入院", "evidence": [1]}],
  "entity": [...], "stance": [...], "action": [...]
}
"""

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request

from .text import contains, normalize, present_terms

# ---------------------------------------------------------------- 词性线索表
# MockClient 用它把候选词归到四类。真实 API 由模型自行判断，不走这张表。
STANCE_CUES = (
    "质疑", "认为", "批评", "指责", "不满", "无法接受", "避重就轻", "说法不一",
    "不充分", "隐瞒", "争议", "追问", "反驳", "支持", "反对", "愤怒",
)
ACTION_CUES = (
    "介入", "要求", "责令", "封存", "追责", "整改", "发布", "说明", "答复",
    "转入", "接受", "安排", "通报", "处罚", "调查", "核查",
)
ENTITY_CUES = (
    "医院", "院方", "家属", "网友", "卫健委", "调查组", "患者", "医生",
    "icu", "部门", "媒体",
)


class BaseClient:
    name = "base"

    def make_card(self, ctx: dict) -> dict:
        raise NotImplementedError

    def judge_same_topic(self, a: str, b: str) -> float:
        """判断两段是否在谈同一件事（0-1）。Mock 用字符重合度近似。"""
        raise NotImplementedError


# ---------------------------------------------------------------- Mock
class MockClient(BaseClient):
    name = "mock"

    def make_card(self, ctx: dict) -> dict:
        cands = [c for c in (ctx.get("candidates") or []) if normalize(c)]
        samples = ctx.get("samples") or []

        # 没有候选词就退化成"高频子串"提取
        if not cands:
            cands = _fallback_terms([s["text"] for s in samples])

        pool = ctx.get("pool") or samples
        core, entity, stance, action = [], [], [], []
        for term in cands[:12]:
            item = {"term": term, "evidence": _evidence(term, pool)}
            if not item["evidence"]:
                continue  # 词必须真的出现过，这是硬规则
            tl = normalize(term)
            if any(normalize(c) in tl for c in STANCE_CUES):
                stance.append(item)
            elif any(normalize(c) in tl for c in ACTION_CUES):
                action.append(item)
            elif any(normalize(c) in tl for c in ENTITY_CUES):
                entity.append(item)
            else:
                core.append(item)

        name = _make_name(core, entity, action, stance)
        return {
            "name": name,
            "core": core,
            "entity": entity,
            "stance": stance,
            "action": action,
        }

    def judge_same_topic(self, a: str, b: str) -> float:
        ta, tb = set(_bigrams(a)), set(_bigrams(b))
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)


def _bigrams(s):
    s = normalize(s)
    if len(s) < 2:
        return [s] if s else []
    return [s[i : i + 2] for i in range(len(s) - 1)]


def _evidence(term, samples):
    """返回该词出现在哪些片段的 uid（最多 3 条）。在整簇里查，不是 5 条样本。"""
    out = []
    for s in samples:
        if normalize(term) in normalize(s["text"]):
            out.append(s["uid"])
        if len(out) >= 3:
            break
    return out


def _fallback_terms(texts):
    from collections import Counter

    cnt = Counter()
    for t in texts:
        for bg in _bigrams(t):
            cnt[bg] += 1
    return [w for w, c in cnt.most_common(20) if c >= 1]


def _make_name(core, entity, action, stance):
    """拼一个短名：优先 名词性词 + 动词性词，最多 2 段。"""
    picked = []
    for bucket in (core, entity, stance, action):
        for it in bucket:
            t = it["term"]
            if len(t) < 2:
                continue
            if t not in picked:
                picked.append(t)
            if len(picked) >= 2:
                break
        if len(picked) >= 2:
            break
    return "·".join(picked) if picked else "未命名"


# ---------------------------------------------------------------- DeepSeek
PROMPT_TEMPLATE = """你是文本挖掘助手。下面是一个「主题簇」，包含 {size} 条内容相近的文本片段。
请总结这个簇在讲什么，输出严格的 JSON（不要多余文字）。

【片段样本】
{samples}

【供参考的高频候选词】
{candidates}

【输出格式】
{{
  "name": "主题名字，**必须用与片段相同的语言**（英文片段就用英文），不超过 4 个词",
  "core":   [{{"term": "议题词", "evidence": [片段编号]}}],
  "entity": [{{"term": "人/机构/地点", "evidence": [片段编号]}}],
  "stance": [{{"term": "评价/态度词", "evidence": [片段编号]}}],
  "action": [{{"term": "行动/行为词", "evidence": [片段编号]}}]
}}

【硬规则】
1. 每个 term 必须**真的出现在**你标注的 evidence 片段里，否则会被校验剔除。
2. 某一类没有就返回空数组 []，不要硬凑。
3. 只保留能代表整个簇的词，不要收通用词（如"问题""情况""事情"）。
4. 每个类最多 5 个词。
"""


class DeepSeekClient(BaseClient):
    """DeepSeek 兼容 OpenAI 的 /chat/completions 接口。

    key 从环境变量 DEEPSEEK_API_KEY 读；模型名在 config.py 里改一行。
    """

    name = "deepseek"

    def __init__(self, model: str, api_key: str = None, base_url: str = None,
                 cache_dir: str = None, temperature: float = 0.0,
                 timeout: int = 120, verbose: bool = True, effort: str = "low"):
        self.model = model
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        self.base_url = (base_url or os.environ.get("DEEPSEEK_BASE_URL")
                         or "https://api.deepseek.com").rstrip("/")
        self.temperature = temperature
        self.timeout = timeout
        self.verbose = verbose
        self.cache_dir = cache_dir or os.path.join("cache", "llm")
        self.effort = effort
        os.makedirs(self.cache_dir, exist_ok=True)
        self.n_calls = 0
        self.n_cache_hits = 0

    # ---------- 缓存
    def _key(self, prompt):
        h = hashlib.sha256(f"{self.model}|{self.temperature}|{prompt}".encode("utf-8"))
        return h.hexdigest()[:32]

    def _cache_get(self, key):
        p = os.path.join(self.cache_dir, key + ".json")
        if os.path.exists(p):
            self.n_cache_hits += 1
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        return None

    def _cache_put(self, key, obj):
        with open(os.path.join(self.cache_dir, key + ".json"), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)

    # ---------- 调用
    def _chat(self, prompt):
        if not self.api_key:
            raise RuntimeError(
                "未设置 DEEPSEEK_API_KEY。请先 export DEEPSEEK_API_KEY=...，"
                "或改用 --llm mock 离线运行。"
            )
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }
        # 低推理档位：主题卡这种任务用不上长链推理，也快得多
        if self.effort:
            payload["reasoning_effort"] = self.effort
        body = json.dumps(payload).encode("utf-8")

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        last_err = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"]
            except Exception as e:  # noqa: BLE001
                last_err = e
                if self.verbose:
                    print(f"  [llm] 第 {attempt + 1} 次失败：{e}")
                time.sleep(2 ** attempt)
        raise RuntimeError(f"LLM 调用失败：{last_err}")

    def make_card(self, ctx):
        samples = "\n".join(
            f"  片段 {s['uid']}: {s['text']}" for s in ctx.get("samples", [])
        )
        cands = "、".join((ctx.get("candidates") or [])[:20]) or "（无）"
        prompt = PROMPT_TEMPLATE.format(
            size=ctx.get("size", 0), samples=samples, candidates=cands
        )

        key = self._key(prompt)
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        raw = self._chat(prompt)
        try:
            obj = _parse_json(raw)
        except ValueError:
            # 模型偶尔吐非法 JSON：重试一次；仍失败则返回空卡（不中断整批）
            try:
                obj = _parse_json(self._chat(prompt))
            except ValueError:
                obj = {"name": "未命名", "_parse_error": True}
        self._cache_put(key, obj)
        self.n_calls += 1
        return obj

    def judge_same_topic(self, a, b):
        prompt = (
            '两段文本是否在谈同一件事？只回 JSON：{"same": true/false, "score": 0-1}\n'
            f"A：{a}\nB：{b}"
        )
        key = self._key(prompt)
        cached = self._cache_get(key)
        if cached is not None:
            return float(cached.get("score", 0.0))
        raw = self._chat(prompt)
        obj = _parse_json(raw)
        self._cache_put(key, obj)
        self.n_calls += 1
        return float(obj.get("score", 0.0))


# ---------------------------------------------------------------- 工具
def _parse_json(raw: str) -> dict:
    """容错解析：模型偶尔会输出多余文字或非法 JSON。"""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # 从第一个 '{' 开始只解析一个完整对象（raw_decode 不会贪心吃到最后）
    i = raw.find("{")
    if i >= 0:
        try:
            obj, _ = json.JSONDecoder().raw_decode(raw[i:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    raise ValueError(f"无法解析模型输出：{raw[:200]}")


def _validate_card(obj: dict, samples) -> dict:
    """证据校验：词必须真的出现在它声明的片段里；不符的整条剔除。

    同时记下 **校验前/后** 的词数，用来算"接地率"。
    只看校验后的结果会恒等于 1（能留下来的当然都通过校验），
    那是一个循环论证的假指标——早期版本就踩过这个坑（ground_rate=1.0000）。
    真正要测的是：模型原始输出的词里，有多少是编的。
    """
    text_by_id = {s["uid"]: s["text"] for s in samples}
    n_raw, n_kept = 0, 0
    out = {"name": str(obj.get("name", "")).strip() or "未命名"}
    for facet in ("core", "entity", "stance", "action"):
        kept = []
        for item in obj.get(facet) or []:
            n_raw += 1
            term = str(item.get("term", "")).strip()
            ev = [e for e in item.get("evidence", []) if e in text_by_id]
            if not term or not ev:
                continue
            real = [e for e in ev if contains(term, text_by_id[e])]
            if real:
                kept.append({"term": term, "evidence": real})
                n_kept += 1
        out[facet] = kept[:5]
    out["stats"] = {"n_raw": n_raw, "n_kept": n_kept}
    return out


def build_client(kind: str, **kwargs) -> BaseClient:
    if kind == "mock":
        return MockClient()
    if kind == "deepseek":
        return DeepSeekClient(**kwargs)
    raise ValueError(f"未知的 llm: {kind}")
