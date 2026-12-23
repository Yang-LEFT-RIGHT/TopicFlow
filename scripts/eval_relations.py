#!/usr/bin/env python
"""用 LLM 评判抽出的关系边的精度

从 out/edges.json 里抽 N 条（高支持度 + 随机），把「句子 + 两个主题 + 关系类型」
交给 LLM，判断这条边是否成立。输出 precision 与样本。

用法：
    python scripts/eval_relations.py --n 60 --llm deepseek
"""

import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from topicflow import config  # noqa: E402
from topicflow.llm import build_client  # noqa: E402

PROMPT = """You are validating a relation extracted from a Wikipedia article.

Sentence: "{sent}"

Extracted relation: topic cluster [{src}] --{rtype}--> topic cluster [{tgt}]
where the type means:
  - 评价 (evaluation): the sentence expresses an evaluation/opinion — criticism, praise,
    controversy, dispute — of {tgt} BY {src} (or from the perspective of {src}).
  - 处置 (action): the sentence describes an action/procedure taken by {src}
    (founded, launched, investigated, banned, appointed, established, removed...) that affects {tgt}.

Does this sentence indeed support this directed relation between these two topic clusters?
Answer with strict JSON only: {{"valid": true or false, "reason": "one short sentence"}}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", default=os.path.join(config.OUT_DIR, "edges.json"))
    ap.add_argument("--cards", default=os.path.join(config.OUT_DIR, "cards.json"))
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--llm", default="deepseek")
    ap.add_argument("--out", default=os.path.join(config.OUT_DIR, "relation_eval.json"))
    args = ap.parse_args()

    with open(args.edges, encoding="utf-8") as f:
        edges = json.load(f)
    with open(args.cards, encoding="utf-8") as f:
        cards = json.load(f)
    names = {c["topic_id"]: c["name"] for c in cards}

    if not edges:
        print("没有边")
        return

    rng = random.Random(42)
    top = sorted(edges, key=lambda e: -e["support"])[: args.n // 2]
    rest = [e for e in edges if e not in top]
    sample = top + rng.sample(rest, min(len(rest), args.n - len(top)))

    llm = build_client(args.llm, model=config.LLM_MODEL,
                       cache_dir=os.path.join(config.ROOT, "cache", "llm"),
                       verbose=False)

    n_valid, results = 0, []
    for e in sample:
        prompt = PROMPT.format(
            sent=(e.get("span") or "").strip()[:500],
            src=names.get(e["source"], "?"),
            tgt=names.get(e["target"], "?"),
            rtype=e["type"],
        )
        try:
            raw = llm._chat(prompt)
            obj = json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip(),
                                    flags=re.MULTILINE))
            valid = bool(obj.get("valid"))
        except Exception as ex:  # noqa: BLE001
            valid, obj = False, {"reason": f"error: {ex}"}
        n_valid += int(valid)
        results.append({"edge": {k: e.get(k) for k in
                                 ("source", "target", "type", "support", "trigger")},
                        "valid": valid, "reason": obj.get("reason", "")})

    prec = n_valid / len(sample)
    print(f"抽样 {len(sample)} 条，判定有效 {n_valid} 条，precision = {prec:.3f}")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"n": len(sample), "valid": n_valid, "precision": prec,
                   "samples": results}, f, ensure_ascii=False, indent=2)
    print(f"写入 {args.out}")


if __name__ == "__main__":
    main()
