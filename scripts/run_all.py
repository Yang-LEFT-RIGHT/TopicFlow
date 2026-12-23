#!/usr/bin/env python
"""命令行入口

在 topicflow/ 目录下运行：
    python scripts/run_all.py
    python scripts/run_all.py --k 4 --lambda 0.3
    python scripts/run_all.py --llm deepseek        # 需要 DEEPSEEK_API_KEY
"""

import argparse
import os
import sys

# Windows 控制台默认 GBK，输出中文会乱码
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from topicflow import config, pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="TopicFlow 主流程")
    ap.add_argument("--llm", default=config.LLM_BACKEND, choices=["mock", "deepseek"])
    ap.add_argument("--k", type=int, default=None, help="固定主题数；不给则自动选")
    ap.add_argument("--lambda", dest="lam", type=float, default=None,
                    help="命中率权重（默认 0.3）")
    ap.add_argument("--no-shuffle", action="store_true", help="跳过乱序消融")
    ap.add_argument("--no-baselines", action="store_true", help="跳过 TextTiling 等基线")
    ap.add_argument("--seed", type=int, default=None, help="覆盖随机种子（多种子用）")
    ap.add_argument("--out-dir", default=None, help="输出目录（默认 out/）")
    ap.add_argument("--embedder", default=None, choices=["hashing", "st"], help="覆盖 config 的向量后端")
    ap.add_argument("--data-dir", default=None,
                    help="数据目录（含 docs.jsonl / segments.jsonl）；默认用 config 里的示例")
    ap.add_argument("--zero-shot", nargs="+", default=None,
                    help="零样本候选边界 jsonl（启用混合主方法：LLM 提候选 + 我们的 DP 取舍）")
    ap.add_argument("--hybrid-peff", type=float, default=None,
                    help="混合模式的有效切分代价（默认 config.HYBRID_PEFF）")
    ap.add_argument("--shuffle-zero-shot", nargs="+", default=None,
                    help="乱序数据上的零样本候选（用于 hybrid 的 shuffle 消融）")
    args = ap.parse_args()

    if args.llm == "deepseek" and not os.environ.get("DEEPSEEK_API_KEY"):
        print("=" * 60)
        print("要调用真实 LLM，请先设置 key：")
        print("  PowerShell:  $env:DEEPSEEK_API_KEY=\"sk-...\"")
        print("  bash:        export DEEPSEEK_API_KEY=sk-...")
        print("或者用离线模式：  python scripts/run_all.py --llm mock")
        print("=" * 60)
        return 2

    pipeline.run(
        llm_kind=args.llm,
        k=args.k,
        lam=args.lam,
        do_shuffle=not args.no_shuffle,
        data_dir=args.data_dir,
        do_baselines=not args.no_baselines,
        seed=args.seed, out_dir=args.out_dir, embedder=args.embedder,
        zero_shot_files=args.zero_shot,
        hybrid_peff=args.hybrid_peff,
        shuffle_zero_shot_files=args.shuffle_zero_shot,
    )


if __name__ == "__main__":
    main()
