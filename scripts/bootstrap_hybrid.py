#!/usr/bin/env python
"""对我们的混合主方法与强基线（LLM 零样本）做逐文档配对 bootstrap 显著性检验。

- 我们：从 out_hybrid_final/stages.jsonl 重新算每篇的 F1/Pk/WD/ARI（阶段编号口径）
- 基线：llm_zero_shot_seg.py 输出的每篇指标
- 重采样单位 = 文档（2000 篇），B=5000
"""

import argparse
import json
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from topicflow import metrics, pipeline  # noqa: E402

BASE = _ROOT


def hybrid_per_doc(out_dir):
    docs, segs, doc_ids, slices, by_doc = pipeline.load_data(
        os.path.join(BASE, "data", "a2000", "docs.jsonl"),
        os.path.join(BASE, "data", "a2000", "segments.jsonl"))
    by = {}
    with open(os.path.join(out_dir, "stages.jsonl"), encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            by.setdefault(o["doc_id"], []).append(o)
    out = {}
    for did in doc_ids:
        d = docs[did]
        n = d["n_seg"]
        st = sorted(by[did], key=lambda x: x["stage"])
        pb = [x["stage"] for x in st if x["stage"] > 1]
        gb = metrics.gold_boundaries(d["gold_sections"])
        lab = np.zeros(n, dtype=int)
        for i, x in enumerate(st):
            lab[x["stage"] - 1:x["segs"][1]] = i
        out[did] = {
            "f1": metrics.boundary_f1(pb, gb, n),
            "pk": metrics.pk(pb, gb, n),
            "windowdiff": metrics.windowdiff(pb, gb, n),
            "ari": metrics.ari(lab, metrics.gold_partition(d, n)),
        }
    return out


def zs_per_doc(files):
    out = {}
    for p in files:
        with open(p, encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                out[o["doc_id"]] = {"f1": o["f1"], "pk": o["pk"],
                                    "windowdiff": o["windowdiff"], "ari": o["ari"]}
    return out


def boot(diff, B=5000, seed=0):
    diff = np.asarray(diff, dtype=float)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = 2.0 * min((means <= 0).mean(), (means >= 0).mean())
    return {"mean": round(float(diff.mean()), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p_two_sided": round(float(p), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(BASE, "out_hybrid_final"))
    ap.add_argument("--zero-shot", nargs="+", default=[
        os.path.join(BASE, "out_zero_shot", "dev_notitle.jsonl"),
        os.path.join(BASE, "out_zero_shot", "test_notitle.jsonl")])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ours = hybrid_per_doc(args.out_dir)
    base = zs_per_doc(args.zero_shot)
    ids = sorted(set(ours) & set(base))
    print(f"docs paired: {len(ids)}")
    res = {}
    for m in ("f1", "pk", "windowdiff", "ari"):
        a = [ours[d][m] for d in ids]
        b = [base[d][m] for d in ids]
        res[m] = {"ours_mean": round(float(np.mean(a)), 4),
                  "baseline_mean": round(float(np.mean(b)), 4),
                  "diff_ours_minus_base": boot([x - y for x, y in zip(a, b)])}
        print(m, res[m])
    out = args.out or os.path.join(args.out_dir, "significance_vs_zeroshot.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"n_docs": len(ids), "B": 5000, "metrics": res}, f,
                  ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
