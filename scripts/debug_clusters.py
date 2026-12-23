"""调试：聚类结果 vs 真实主题的交叉表

用法（在 topicflow/ 目录下）：
    python scripts/debug_clusters.py [k]
"""

import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from topicflow import cluster, config, pipeline  # noqa: E402
from topicflow.embed import build_embedder  # noqa: E402


def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    docs, segs, doc_ids, slices, by_doc = pipeline.load_data(config.DOCS_FILE, config.SEGS_FILE)
    X = build_embedder(config.EMBEDDER, dim=config.EMBED_DIM).fit_transform([s["text"] for s in segs])
    assign, C = cluster.kmeans_cosine(X, k, seed=config.SEED)

    topic_of = {}
    for d in docs.values():
        for pos, t in enumerate(d.get("topic_of_seg", []), start=1):
            topic_of[f"{d['doc_id']}#{pos}"] = f"Z{t}"

    table = defaultdict(Counter)
    for a, s in zip(assign, segs):
        table[int(a)][topic_of.get(s["uid"], "?")] += 1

    print(f"K={k}  行=簇, 列=真实主题")
    truth = Counter(topic_of.values())
    print("真实主题分布:", dict(sorted(truth.items())))
    for cid in sorted(table):
        row = table[cid]
        total = sum(row.values())
        parts = "  ".join(f"{t}:{n}" for t, n in sorted(row.items()))
        print(f"  cluster {cid} (n={total:>2d}): {parts}")

    print("\n各簇代表片段：")
    for cid in sorted(table):
        idx = [i for i, a in enumerate(assign) if a == cid]
        print(f"  --- cluster {cid} ---")
        for i in idx[:4]:
            print(f"    [{topic_of.get(segs[i]['uid'],'?')}] {segs[i]['text']}")


if __name__ == "__main__":
    main()
