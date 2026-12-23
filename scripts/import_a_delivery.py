#!/usr/bin/env python
"""把 A 同学交付的语料转换成 topicflow 的规范格式

**只读** `TopicFlow_A_数据与复现(1)/data/`，不改它一个字节；
输出写到 `topicflow/data/a2000/`。

两边的约定差异（这是最容易踩的地方）：

| 项目 | A 的交付 | topicflow |
|---|---|---|
| 区间 | **0 基、左闭右开** `[start, end)` | **1 基、闭区间** `[start, end]` |
| seg_id | **0 基** | **1 基** |
| pos | 归一化浮点 `seg_id/(n_seg-1)` | **1 基序号**（用于排序与定位） |
| section_id | 无 | 由 gold_sections 反推 |

换算关系：
    start_1based = start_0based + 1
    end_1based   = end_0based        （因为 0 基右开 = 1 基闭）
    seg_id_1based = seg_id_0based + 1

用法：
    python scripts/import_a_delivery.py                 # 全量 2000 篇
    python scripts/import_a_delivery.py --limit 50      # 只转 50 篇（冒烟测试）
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DEFAULT_SRC = os.path.join(os.path.dirname(ROOT), "TopicFlow_A_数据与复现(1)", "data")


def read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC, help="A 交付的 data/ 目录")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "a2000"))
    ap.add_argument("--limit", type=int, default=0, help="只转前 N 篇（0=全部）")
    ap.add_argument("--offset", type=int, default=0, help="跳过前 N 篇（做 dev/test 划分）")
    args = ap.parse_args()

    src_docs = os.path.join(args.src, "docs.jsonl")
    src_segs = os.path.join(args.src, "segments.jsonl")
    for p in (src_docs, src_segs):
        if not os.path.exists(p):
            sys.exit(f"找不到 {p}")

    docs = read_jsonl(src_docs)
    segs = read_jsonl(src_segs)
    if args.limit or args.offset:
        sel = docs[args.offset: args.offset + args.limit] if args.limit else docs[args.offset:]
        keep = {d["doc_id"] for d in sel}
        docs = [d for d in docs if d["doc_id"] in keep]
        segs = [s for s in segs if s["doc_id"] in keep]

    # doc_id -> {0基 seg_id: 1基 section编号}
    sec_of = {}
    for d in docs:
        m = {}
        for i, g in enumerate(d["gold_sections"], start=1):
            for p in range(g["start"], g["end"]):
                m[p] = i
        sec_of[d["doc_id"]] = m

    out_docs, out_segs = [], []
    n_conv = 0
    for d in docs:
        did = d["doc_id"]
        gold = []
        for i, g in enumerate(d["gold_sections"], start=1):
            gold.append({
                "sec": i,
                "start": g["start"] + 1,          # 0基左闭 -> 1基
                "end": g["end"],                  # 0基右开 -> 1基闭
                "heading": g["heading"],
                "is_template": bool(g.get("is_template", False)),
            })
        out_docs.append({
            "doc_id": did,
            "title": d.get("title", ""),
            "n_seg": d["n_seg"],
            "gold_sections": gold,
            "source": "topicflow_a",
        })

    for s in segs:
        did = s["doc_id"]
        sid1 = s["seg_id"] + 1
        out_segs.append({
            "doc_id": did,
            "seg_id": sid1,
            "pos": sid1,                          # 1 基序号
            "section_id": sec_of[did].get(s["seg_id"]),
            "orig_seg_id": s["seg_id"],           # 保留 0 基原号，便于回溯 A 的 provenance
            "text": s["text"],
        })
        n_conv += 1

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "docs.jsonl"), "w", encoding="utf-8") as f:
        for d in out_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "segments.jsonl"), "w", encoding="utf-8") as f:
        for s in out_segs:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # 自检：区间必须连续覆盖 [1, n_seg]
    bad = 0
    for d in out_docs:
        cur = 1
        for g in d["gold_sections"]:
            if g["start"] != cur:
                bad += 1
                break
            cur = g["end"] + 1
        if cur != d["n_seg"] + 1:
            bad += 1

    print(f"转换完成：{len(out_docs)} 篇 · {n_conv} 片段 -> {args.out}")
    print(f"区间自检：{'通过' if bad == 0 else f'{bad} 篇不通过'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
