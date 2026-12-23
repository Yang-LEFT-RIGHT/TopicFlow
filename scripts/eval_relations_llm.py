"""用 deepseek-v4-pro 作裁判，评估 LLM 抽取的中文实体关系精度

裁判模型与抽取模型不同（flash vs pro），降低自证偏差。
"""

import concurrent.futures as cf
import json
import os
import random
import re
import sys
import urllib.request

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

PROMPT = """下面是一条从中文新闻句子里抽取的有向关系，请判断它是否成立。

证据句：{sent}

关系：{src} --{rtype}--> {tgt}

类型含义：
- 批评：{src} 批评/质疑/不满 {tgt}
- 支持：{src} 支持/肯定 {tgt}
- 回应：{src} 回应/答复 {tgt}
- 对比：{src} 与 {tgt} 形成对比
- 归因：{src} 被归因为 {tgt} 的起因
- 处置：{src} 对 {tgt} 采取调查/处罚/逮捕/整改/赔偿等行动

只输出 JSON：{{"valid": true/false, "reason": "一句话"}}
"""


def chat(key, model, prompt, timeout=120):
    body = json.dumps({"model": model,
                       "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0.0,
                       "response_format": {"type": "json_object"}}).encode()
    req = urllib.request.Request(
        "https://api.deepseek.com/chat/completions", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + key}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())["choices"][0]["message"]["content"]


def main():
    key = os.environ["DEEPSEEK_API_KEY"]
    edges = json.load(open(os.path.join(BASE, "out_news", "llm_edges.json"),
                           encoding="utf-8"))
    rng = random.Random(11)
    n = min(80, len(edges))
    top = sorted(edges, key=lambda e: -e["support"])[: n // 2]
    rest = [e for e in edges if e not in top]
    sample = top + rng.sample(rest, min(len(rest), n - len(top)))
    print(f"抽样 {len(sample)} / {len(edges)}")

    def judge(e):
        sent = (e.get("spans") or [""])[0]
        try:
            raw = chat(key, "deepseek-v4-pro",
                       PROMPT.format(sent=sent, src=e["source"], tgt=e["target"],
                                     rtype=e["type"]))
            obj = json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M))
            return bool(obj.get("valid")), obj.get("reason", "")
        except Exception as ex:  # noqa: BLE001
            return False, str(ex)[:80]

    res = []
    with cf.ThreadPoolExecutor(max_workers=5) as ex:
        for e, (ok, why) in zip(sample, ex.map(judge, sample)):
            res.append({**e, "valid": ok, "reason": why})
    nv = sum(1 for r in res if r["valid"])
    print(f"有效 {nv}/{len(res)}  precision = {nv/len(res):.3f}")
    for r in res[:12]:
        print(f"  {'✓' if r['valid'] else '✗'} {r['source']} --{r['type']}--> {r['target']}"
              f" | {r['reason'][:46]}")
    with open(os.path.join(BASE, "out_news", "llm_edges_eval.json"), "w",
              encoding="utf-8") as f:
        json.dump({"n": len(res), "valid": nv, "precision": nv / len(res),
                   "samples": res[:40]}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
