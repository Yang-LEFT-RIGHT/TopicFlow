#!/usr/bin/env python
"""混合主方法的 shuffle 消融（离线，不重跑 pipeline 全流程）

- 用 out_hybrid_final/traj.npz 里的 score / transition
- 乱序后的零样本候选来自 scripts/llm_zero_shot_seg.py --data-dir data/a2000_shuf
- 排列与 pipeline.run_shuffle 完全一致：rng = default_rng(config.SEED)，按 doc_id 顺序
  每篇 rng.permutation(n)
- 打乱后：对数后验 = forward_backward(score[perm], T, beta)；
  候选约束 DP 用打乱后零样本的 boundaries；再把标签映射回原位置，和原金标比
"""

import argparse
import json
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from topicflow import config, decode, metrics, pipeline  # noqa: E402
from topicflow import score as scoring  # noqa: E402


def _stage_labels_from_file(path, doc_ids):
    per = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            per.setdefault(o["doc_id"], []).append(o["stage"])
    out = {}
    for d in doc_ids:
        st = sorted(per.get(d, []))
        out[d] = st
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(_ROOT, "data", "a2000"))
    ap.add_argument("--traj", default=os.path.join(_ROOT, "out_hybrid_final", "traj.npz"))
    ap.add_argument("--zero-shot-shuf", default=os.path.join(_ROOT, "out_zero_shot", "full_shuf.jsonl"))
    ap.add_argument("--stages", default=os.path.join(_ROOT, "out_hybrid_final", "stages.jsonl"))
    ap.add_argument("--peff", type=float, default=config.HYBRID_PEFF)
    ap.add_argument("--out", default=os.path.join(_ROOT, "out_hybrid_final", "shuffle_hybrid.json"))
    args = ap.parse_args()

    docs, segs, doc_ids, slices, by_doc = pipeline.load_data(
        os.path.join(args.data_dir, "docs.jsonl"),
        os.path.join(args.data_dir, "segments.jsonl"))
    z = np.load(args.traj)
    S = z["score"].astype(np.float32)
    T = z["transition"].astype(np.float32)
    beta = 2.0 / (float(S.std()) + 1e-6)

    zs = {}
    with open(args.zero_shot_shuf, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            zs[o["doc_id"]] = o["boundaries"]

    base_stage_starts = _stage_labels_from_file(args.stages, doc_ids)

    acc = {k: {"ari": [], "f1": []} for k in ("base", "ours", "free_before", "free_after")}
    rng = np.random.default_rng(config.SEED)
    for doc_id, (s, e) in zip(doc_ids, slices):
        d = docs[doc_id]
        n = e - s
        gold_lab = metrics.gold_partition(d, n)
        gold_b = metrics.gold_boundaries(d["gold_sections"])

        # 原顺序：混合方法的阶段
        starts = base_stage_starts[doc_id]
        lab0 = np.zeros(n, dtype=int)
        for i, st in enumerate(starts):
            end = starts[i + 1] - 1 if i + 1 < len(starts) else n
            lab0[st - 1:end] = i
        acc["base"]["ari"].append(metrics.ari(lab0, gold_lab))
        pb0 = [x for x in starts if x > 1]
        acc["base"]["f1"].append(metrics.boundary_f1(pb0, gold_b, n))

        # 顺序无关对照
        free_lab = S[s:e].argmax(axis=1)
        acc["free_before"]["ari"].append(metrics.ari(free_lab, gold_lab))
        acc["free_before"]["f1"].append(
            metrics.boundary_f1([i + 1 for i in range(1, n) if free_lab[i] != free_lab[i - 1]],
                                gold_b, n))

        perm = rng.permutation(n)
        # 顺序无关：打乱后映射回来，必然与打乱前逐位相同
        free_back = np.empty(n, dtype=int)
        free_back[perm] = free_lab[perm]
        acc["free_after"]["ari"].append(metrics.ari(free_back, gold_lab))
        acc["free_after"]["f1"].append(
            metrics.boundary_f1([i + 1 for i in range(1, n) if free_back[i] != free_back[i - 1]],
                                gold_b, n))

        # 混合方法在打乱后的序列上重跑：后验 + 候选约束 DP
        post_shuf = scoring.forward_backward(S[s:e][perm], T, [(0, n)], beta=beta)
        logp = np.log(np.clip(post_shuf, 1e-12, 1.0))
        dd = np.full(n, -1e9)
        for b in zs.get(doc_id, []):
            if 2 <= b <= n:
                dd[b - 1] = 1.0
        segs_shuf = decode.dp_segment(logp, dd, penalty=args.peff + 1.0, alpha=1.0)
        lab_shuf = decode.stage_ids_from_segments(segs_shuf, n)
        # 按乱序解码的阶段编号映射回原文，不能在恢复原序后重新分段。
        lab_back = np.empty(n, dtype=int)
        lab_back[perm] = lab_shuf
        acc["ours"]["ari"].append(metrics.ari(lab_back, gold_lab))
        acc["ours"]["f1"].append(
            metrics.boundary_f1([i + 1 for i in range(1, n) if lab_back[i] != lab_back[i - 1]],
                                gold_b, n))

    m = {k: {"ari": round(float(np.mean(v["ari"])), 4),
             "f1": round(float(np.mean(v["f1"])), 4)} for k, v in acc.items()}
    res = {
        "ours": {"ari_before": m["base"]["ari"], "ari_after": m["ours"]["ari"],
                 "f1_before": m["base"]["f1"], "f1_after": m["ours"]["f1"]},
        "order_free": {"ari_before": m["free_before"]["ari"],
                       "ari_after": m["free_after"]["ari"],
                       "f1_before": m["free_before"]["f1"],
                       "f1_after": m["free_after"]["f1"]},
        "beta": round(float(beta), 2),
        "n_docs": len(doc_ids),
        "peff": args.peff,
    }
    print(json.dumps(res, ensure_ascii=False, indent=1))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
