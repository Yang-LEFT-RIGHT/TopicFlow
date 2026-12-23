#!/usr/bin/env python
"""用 LLM 从语料中抽实体级关系（有向、带类型、带证据）

用法（在 topicflow/ 目录下）：
    python scripts/extract_relations_llm.py --data-dir data/news --cards out_news/cards.json \
        --out out_news/llm_edges.json

需要 DEEPSEEK_API_KEY。抽取结果带缓存（cache/rel/*.jsonl），重跑不重复花钱。
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from topicflow import config, pipeline  # noqa: E402
from topicflow.relations_llm import extract_llm  # noqa: E402
from topicflow.text import normalize  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/news")
    ap.add_argument("--cards", default="out_news/cards.json")
    ap.add_argument("--out", default="out_news/llm_edges.json")
    ap.add_argument("--model", default=config.LLM_MODEL)
    ap.add_argument("--min-support", type=int, default=1)
    args = ap.parse_args()

    docs, segs, dids, slices, _ = pipeline.load_data(
        os.path.join(args.data_dir, "docs.jsonl"),
        os.path.join(args.data_dir, "segments.jsonl"))
    cards = json.load(open(args.cards, encoding="utf-8"))

    key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not key:
        sys.exit("需要设置 DEEPSEEK_API_KEY")

    cache = os.path.join(config.ROOT, "cache", "rel_llm.jsonl")
    edges = extract_llm(segs, cards, api_key=key, model=args.model,
                        cache_path=cache, min_support=args.min_support)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(edges, f, ensure_ascii=False, indent=1)
    print(f"写入 {args.out}（{len(edges)} 条边）")
    for e in edges[:10]:
        print(f"  {e['source']} --{e['type']}--> {e['target']}  support={e['support']}")


if __name__ == "__main__":
    main()
