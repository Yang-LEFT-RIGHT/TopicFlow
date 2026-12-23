#!/usr/bin/env python
"""消融实验：逐个去掉设计里的组件，看每个组件贡献多少

用法（在 topicflow/ 目录下）：
    python scripts/ablate.py --data-dir data/a300 --k 60 --llm mock
    python scripts/ablate.py --data-dir data/a1700 --k 60 --llm deepseek

每次运行都会跑完整流水线（不做基线与乱序，省时间），把结果追加到
`out/ablations.json`。
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from topicflow import config, pipeline  # noqa: E402

# name -> 临时覆盖 config 的属性
CONFIGS = [
    ("full", {}),
    ("w/o 主题卡权重 (λ=0)", {"LAMBDA_HIT": 0.0}),
    ("w/o 位置先验 (γ=0)", {"POS_PRIOR_GAMMA": 0.0}),
    ("w/o 边界先验 (α=0)", {"DP_ALPHA": 0.0}),
    ("w/o DP 解码 (argmax+合并)", {"DECODER": "runs"}),
    ("w/o 篇内去均值", {"CENTER_BY_DOC": False}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/a300")
    ap.add_argument("--k", type=int, default=60)
    ap.add_argument("--llm", default="mock")
    ap.add_argument("--out", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--embedder", default=None)
    args = ap.parse_args()

    out_path = args.out or os.path.join(config.OUT_DIR, "ablations.json")
    results = []
    if os.path.exists(out_path):
        try:
            with open(out_path, encoding="utf-8") as f:
                results = json.load(f)
        except Exception:
            results = []

    for name, overrides in CONFIGS:
        saved = {}
        for k, v in overrides.items():
            saved[k] = getattr(config, k)
            setattr(config, k, v)
        try:
            print(f"\n=== 消融: {name} ===")
            config.REL_MODE = "none"
            r = pipeline.run(llm_kind=args.llm, k=args.k, do_shuffle=False,
                             do_baselines=False, data_dir=args.data_dir,
                             verbose=True, out_dir=args.out_dir,
                             embedder=args.embedder)
            m = r["report"]
            row = {
                "variant": name,
                "k": args.k,
                "data_dir": args.data_dir,
                "llm": args.llm,
                "boundary_f1": m["boundary_f1"],
                "pk": m["pk"],
                "windowdiff": m["windowdiff"],
                "ari": m["ari"],
                "label_match": m["label_match"],
                "ground_rate": m["ground_rate"],
            }
            results.append(row)
            print(f"  -> F1={row['boundary_f1']:.4f} ARI={row['ari']:.4f}")
        except Exception as e:  # noqa: BLE001
            print(f"  !! 失败: {e}")
        finally:
            for k, v in saved.items():
                setattr(config, k, v)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n已写入 {out_path}")


if __name__ == "__main__":
    main()
