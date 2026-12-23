#!/usr/bin/env python
"""LLM 零样本切分基线：不给任何训练/主题模型，直接让 LLM 切阶段

输入：一篇文档的全部片段，编号 1..n
输出：阶段（每段起止 + 标题），由输出阶段 start 得到边界位置
评测：同一金标（章节标题边界）、同一套指标（F1/Pk/WD/ARI），在同一份 dev/test 上

用法：
    python scripts/llm_zero_shot_seg.py --data-dir data/a300 --out out_zero_shot/dev.jsonl
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import threading
import time

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from topicflow import config, metrics, pipeline  # noqa: E402
from topicflow.llm import build_client  # noqa: E402

PROMPT = """You are a careful text-segmentation assistant. Below is one Wikipedia article,
split into {n} paragraphs (each prefixed with its 1-based index). The article title is: "{title}"

Your task: segment the article into topical stages. A stage is a contiguous run of
paragraphs discussing the same topic; start a new stage when the topic changes.

Paragraphs:
{texts}

Return ONLY strict JSON of the form:
{{"stages":[{{"start":1,"end":3,"title":"..."}}, ...]}}

Rules:
- stages must cover every paragraph exactly once, in order, from 1 to {n};
- use as few stages as reasonable (typically 2-8);
- titles are short English phrases;
- do not add commentary.
"""


def build_prompt(doc, segs_doc):
    texts = "\n".join(f"[{i}] {s['text']}" for i, s in enumerate(segs_doc, start=1))
    return PROMPT.format(title=doc.get("title", ""), n=len(segs_doc), texts=texts)


def parse_stages(raw, n):
    """把模型输出解析为 [(start, title)]，按 start 排序、保证从 1 开始。"""
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    obj = None
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        i = raw.find("{")
        if i >= 0:
            try:
                obj = json.JSONDecoder().raw_decode(raw[i:])[0]
            except Exception:  # noqa: BLE001
                obj = None
    if not isinstance(obj, dict):
        return None

    items = []
    st = obj.get("stages")
    if isinstance(st, list):
        for x in st:
            if isinstance(x, dict):
                s = x.get("start")
                if isinstance(s, (int, float)):
                    items.append((int(s), str(x.get("title", ""))))
            elif isinstance(x, (int, float)):
                items.append((int(x), ""))
    if not items:
        b = obj.get("boundaries")
        if isinstance(b, list):
            items = [(int(x), "") for x in b if isinstance(x, (int, float))]
    if not items:
        return None

    # 0 基 -> 1 基
    if min(s for s, _ in items) == 0:
        items = [(s + 1, t) for s, t in items]
    items = sorted({s: t for s, t in items}.items())
    if not items or items[0][0] > 1:
        items = [(1, "")] + items
    items = [(s, t) for s, t in items if 1 <= s <= n]
    return items


def labels_from_stages(stages, n):
    lab = np.zeros(n, dtype=int)
    bounds = [s for s, _ in stages if s > 1]
    bset = set(bounds)
    cur = 0
    for i in range(2, n + 1):
        if i in bset:
            cur += 1
        lab[i - 1] = cur
    return lab, bounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(_ROOT, "data", "a300"))
    ap.add_argument("--out", default=os.path.join(_ROOT, "out_zero_shot", "dev.jsonl"))
    ap.add_argument("--model", default=config.LLM_MODEL)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--title", action="store_true", help="给模型文章标题（默认不给）")
    args = ap.parse_args()

    key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not key:
        sys.exit("需要设置 DEEPSEEK_API_KEY")

    docs, segs, doc_ids, slices, by_doc = pipeline.load_data(
        os.path.join(args.data_dir, "docs.jsonl"),
        os.path.join(args.data_dir, "segments.jsonl"))
    if args.max_docs:
        doc_ids = doc_ids[: args.max_docs]

    cache_path = os.path.join(_ROOT, "cache", f"zero_shot_{args.model}.jsonl")
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                cache[o["h"]] = o

    prompts = {}
    for did in doc_ids:
        p = build_prompt(docs[did] if args.title else {"title": ""}, by_doc[did])
        h = hashlib.sha256(p.encode("utf-8")).hexdigest()[:24]
        prompts[did] = (h, p)

    todo = [did for did in doc_ids if prompts[did][0] not in cache]
    print(f"docs={len(doc_ids)}  segs={sum(len(by_doc[d]) for d in doc_ids)}  "
          f"needs LLM={len(todo)}  cached={len(doc_ids)-len(todo)}")

    client = build_client("deepseek", model=args.model,
                          cache_dir=os.path.join(_ROOT, "cache", "llm"), verbose=False,
                          timeout=60)
    lock = threading.Lock()
    done = [0]
    cache_fp = None
    if todo:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        cache_fp = open(cache_path, "a", encoding="utf-8")  # 每完成一篇立刻落盘，可断点续跑

    def work(did):
        h, p = prompts[did]
        raw = None
        for attempt in range(3):
            try:
                raw = client._chat(p)
                break
            except Exception:  # noqa: BLE001
                time.sleep(1 + attempt)
        rec = {"h": h, "doc_id": did, "raw": raw}
        with lock:
            cache[h] = rec
            if cache_fp is not None and raw is not None:
                cache_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cache_fp.flush()
            done[0] += 1
            if done[0] % 25 == 0:
                print(f"  ... {done[0]}/{len(todo)}")
        return rec

    if todo:
        with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(work, todo))
        if cache_fp is not None:
            cache_fp.close()

    # ---- 评测
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    f1s, pks, wds, aris, nst = [], [], [], [], []
    n_fail = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for did in doc_ids:
            d = docs[did]
            n = len(by_doc[did])
            h, _ = prompts[did]
            raw = cache.get(h, {}).get("raw")
            stages = parse_stages(raw, n) if raw else None
            if not stages:
                n_fail += 1
                stages = [(1, "")]
            lab, pred_b = labels_from_stages(stages, n)
            gold_b = metrics.gold_boundaries(d["gold_sections"])
            f1 = metrics.boundary_f1(pred_b, gold_b, n)
            pk = metrics.pk(pred_b, gold_b, n)
            wd = metrics.windowdiff(pred_b, gold_b, n)
            ar = metrics.ari(lab, metrics.gold_partition(d, n))
            f1s.append(f1); pks.append(pk); wds.append(wd); aris.append(ar)
            nst.append(len(stages))
            f.write(json.dumps({
                "doc_id": did, "n_seg": n,
                "stages": [{"start": s, "title": t} for s, t in stages],
                "boundaries": pred_b,
                "f1": round(f1, 4), "pk": round(pk, 4),
                "windowdiff": round(wd, 4), "ari": round(ar, 4),
                "parse_fail": bool(not parse_stages(raw, n) if raw else True),
            }, ensure_ascii=False) + "\n")

    res = {"method": "llm_zero_shot", "data_dir": args.data_dir,
           "n_docs": len(doc_ids), "n_seg": sum(len(by_doc[d]) for d in doc_ids),
           "title_given": bool(args.title),
           "boundary_f1": round(float(np.mean(f1s)), 4),
           "pk": round(float(np.mean(pks)), 4),
           "windowdiff": round(float(np.mean(wds)), 4),
           "ari": round(float(np.mean(aris)), 4),
           "mean_stages": round(float(np.mean(nst)), 2),
           "parse_fail": n_fail}
    with open(args.out.replace(".jsonl", "_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
