"""用当前配置的 pen/α 重算基线（BERTopic* / TopicGPT*）的共享解码器指标

读 out_baselines/<method>/.../seg_scores.npz（含 uids/label/score），
重算 HMM + DP（与主表同参），写回该目录的 metrics_<suffix>.json。
"""

import argparse
import json
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from topicflow import decode, metrics, pipeline  # noqa: E402
from topicflow import score as scoring  # noqa: E402

BASE = _ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", help="seg_scores.npz 路径")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pen", type=float, default=10.0)
    ap.add_argument("--alpha", type=float, default=4.0)
    ap.add_argument("--suffix", default="a4")
    args = ap.parse_args()

    docs, segs, doc_ids, slices, _ = pipeline.load_data(
        os.path.join(BASE, "data", "a2000", "docs.jsonl"),
        os.path.join(BASE, "data", "a2000", "segments.jsonl"))
    z = np.load(args.npz, allow_pickle=True)
    score = z["score"].astype(np.float32)
    label = z["label"]
    K = score.shape[1]

    X = None
    cdir = os.path.join(BASE, "cache")
    for f in sorted(os.listdir(cdir)):
        if f.startswith("emb_BAAI_bge-base-en-v1.5_") and f.endswith(".npy"):
            X = np.load(os.path.join(cdir, f)).astype(np.float32)
            break
    for (s, e) in slices:
        X[s:e] = X[s:e] - X[s:e].mean(axis=0, keepdims=True)
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    nrm[nrm == 0] = 1
    X = X / nrm

    T = scoring.estimate_transition(label.astype(int), slices, K)
    beta = 2.0 / (float(score.std()) + 1e-6)
    post = scoring.forward_backward(score, T, slices, beta=beta)

    f1s, pks, wds, aris, nst = [], [], [], [], []
    for doc_id, (s, e) in zip(doc_ids, slices):
        d = docs[doc_id]
        n = e - s
        sg = decode.decode_doc(post, X, s, e, penalty=args.pen, alpha=args.alpha,
                               prior="depth")
        nst.append(len(sg))
        lab = decode.stage_ids_from_segments(sg, n)
        gb = metrics.gold_boundaries(d["gold_sections"])
        pb = [i + 1 for i in range(1, n) if lab[i] != lab[i - 1]]
        f1s.append(metrics.boundary_f1(pb, gb, n))
        pks.append(metrics.pk(pb, gb, n))
        wds.append(metrics.windowdiff(pb, gb, n))
        aris.append(metrics.ari(lab, metrics.gold_partition(d, n)))

    res = {"boundary_f1": round(float(np.mean(f1s)), 4),
           "pk": round(float(np.mean(pks)), 4),
           "windowdiff": round(float(np.mean(wds)), 4),
           "ari": round(float(np.mean(aris)), 4),
           "mean_stages": round(float(np.mean(nst)), 2),
           "pen": args.pen, "alpha": args.alpha}
    out = args.out or os.path.join(os.path.dirname(args.npz), f"metrics_{args.suffix}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(os.path.relpath(args.npz, BASE), json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
