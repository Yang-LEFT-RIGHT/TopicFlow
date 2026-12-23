#!/usr/bin/env python
"""混合解码：零样本候选边界 + 我们的 DP 取舍（只允许在候选位置切）

- 候选来自 `scripts/llm_zero_shot_seg.py` 的 jsonl（每条含 doc_id / boundaries）
- DP 的目标仍是我们的 HMM 对数后验：sum log P(topic_t) − (penalty − alpha·d_k)
- 位置 k 若是候选：d[k]=1（每刀有效代价 = peff）；否则 d[k]=−1e9（禁止切）
- peff 在 dev 上定为 2

用法:
  python scripts/hybrid_decode.py --data-dir data/a2000 \
      --traj out_bge_ens/traj.npz \
      --zero-shot out_zero_shot/dev_notitle.jsonl out_zero_shot/test_notitle.jsonl \
      --peff 2 --out out_hybrid/metrics.json
"""

import argparse
import json
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from topicflow import decode, metrics, pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(_ROOT, "data", "a2000"))
    ap.add_argument("--traj", default=os.path.join(_ROOT, "out_bge_ens", "traj.npz"))
    ap.add_argument("--zero-shot", nargs="+", required=True)
    ap.add_argument("--peff", type=float, default=2.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    docs, segs, doc_ids, slices, by_doc = pipeline.load_data(
        os.path.join(args.data_dir, "docs.jsonl"),
        os.path.join(args.data_dir, "segments.jsonl"))
    post = np.load(args.traj)["posterior"]

    zs = {}
    for fn in args.zero_shot:
        with open(fn, encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                zs[o["doc_id"]] = o["boundaries"]

    f1s, pks, wds, aris, nst = [], [], [], [], []
    for did, (s, e) in zip(doc_ids, slices):
        n = e - s
        logp = np.log(np.clip(post[s:e], 1e-12, 1.0))
        d = np.full(n, -1e9)
        for b in zs.get(did, []):
            if 2 <= b <= n:
                d[b - 1] = 1.0
        # 掩码靠 alpha*d 生效：allowed 位置每刀代价 = penalty - alpha = peff
        sg = decode.dp_segment(logp, d, penalty=args.peff + 1.0, alpha=1.0)
        gb = metrics.gold_boundaries(docs[did]["gold_sections"])
        pb = [a + 1 for a, b, c in sg if a > 0]
        f1s.append(metrics.boundary_f1(pb, gb, n))
        pks.append(metrics.pk(pb, gb, n))
        wds.append(metrics.windowdiff(pb, gb, n))
        pl = np.zeros(n, dtype=int)
        for j, (a, b, c) in enumerate(sg):
            pl[a:b + 1] = j
        aris.append(metrics.ari(pl, metrics.gold_partition(docs[did], n)))
        nst.append(len(sg))

    res = {"method": "llm_zero_shot_candidates+our_dp",
           "n_docs": len(doc_ids), "peff": args.peff,
           "boundary_f1": round(float(np.mean(f1s)), 4),
           "pk": round(float(np.mean(pks)), 4),
           "windowdiff": round(float(np.mean(wds)), 4),
           "ari": round(float(np.mean(aris)), 4),
           "mean_stages": round(float(np.mean(nst)), 2)}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
