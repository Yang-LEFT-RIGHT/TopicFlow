#!/usr/bin/env python
"""生成「篇内乱序」数据集，供零样本候选的 shuffle 消融使用。

排列与 topicflow/pipeline.py::run_shuffle 相同：rng = default_rng(config.SEED)，
按 doc_id 顺序每篇 rng.permutation(n)。
"""
import argparse, json, os, sys
import numpy as np
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
from topicflow import config, pipeline

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(_ROOT, "data", "a2000"))
    ap.add_argument("--out-dir", default=os.path.join(_ROOT, "data", "a2000_shuf"))
    args = ap.parse_args()

    docs, segs, doc_ids, slices, by_doc = pipeline.load_data(
        os.path.join(args.data_dir, "docs.jsonl"),
        os.path.join(args.data_dir, "segments.jsonl"))
    rng = np.random.default_rng(config.SEED)
    out_segs = []
    for doc_id, (s, e) in zip(doc_ids, slices):
        n = e - s
        perm = rng.permutation(n)
        rows = by_doc[doc_id]
        for pos, idx in enumerate(perm, start=1):
            s0 = dict(rows[int(idx)])
            s0["seg_id"] = pos
            s0["pos"] = pos
            out_segs.append(s0)
    os.makedirs(args.out_dir, exist_ok=True)
    # docs 原样复制
    with open(os.path.join(args.data_dir, "docs.jsonl"), encoding="utf-8") as fi, \
         open(os.path.join(args.out_dir, "docs.jsonl"), "w", encoding="utf-8") as fo:
        for line in fi:
            fo.write(line)
    with open(os.path.join(args.out_dir, "segments.jsonl"), "w", encoding="utf-8") as fo:
        for s0 in out_segs:
            fo.write(json.dumps(s0, ensure_ascii=False) + "\n")
    print("shuffled docs:", len(doc_ids), "segs:", len(out_segs), "->", args.out_dir)

if __name__ == "__main__":
    main()
