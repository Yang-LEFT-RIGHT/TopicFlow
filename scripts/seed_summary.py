#!/usr/bin/env python
"""汇总混合主方法在多个聚类种子上的结果（seed 42 = out_hybrid_final，7、13 另跑）"""

import json
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_run(out_dir):
    with open(os.path.join(_ROOT, out_dir, "metrics.json"), encoding="utf-8") as f:
        m = json.load(f)
    per = {}
    with open(os.path.join(_ROOT, out_dir, "stages.jsonl"), encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            per[o["doc_id"]] = per.get(o["doc_id"], 0) + 1
    return {
        "f1": m["boundary_f1"], "pk": m["pk"],
        "windowdiff": m["windowdiff"], "ari": m["ari"],
        "label_match": m["label_match"], "ground_rate": m["ground_rate"],
        "mean_stages": round(float(np.mean(list(per.values()))), 2),
    }


def main():
    runs = {"seed42": "out_hybrid_final", "seed7": "out_hybrid_seed7",
            "seed13": "out_hybrid_seed13"}
    res = {}
    for name, d in runs.items():
        p = os.path.join(_ROOT, d, "metrics.json")
        if not os.path.exists(p):
            print(f"[skip] {name}: {d} 还没跑完")
            continue
        res[name] = load_run(d)
    for name, r in res.items():
        print(f"{name:<8}", r)
    if len(res) == len(runs):
        keys = ["f1", "pk", "windowdiff", "ari", "label_match", "ground_rate", "mean_stages"]
        summary = {}
        for k in keys:
            vals = np.array([res[n][k] for n in runs], dtype=float)
            summary[k] = {"mean": round(float(vals.mean()), 4),
                          "std": round(float(vals.std(ddof=1)), 4),
                          "min": round(float(vals.min()), 4),
                          "max": round(float(vals.max()), 4)}
        out = {"seeds": list(runs), "runs": res, "summary": summary}
        print("\nmean ± std (n=3 seeds):")
        for k in keys:
            print(f"  {k:<12} {summary[k]['mean']:.4f} ± {summary[k]['std']:.4f}")
        with open(os.path.join(_ROOT, "out_hybrid_final", "seeds_summary.json"), "w",
                  encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
