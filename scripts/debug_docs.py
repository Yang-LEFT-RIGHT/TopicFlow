"""调试：单篇文档的「gold / 原始argmax / 平滑后 / 阶段」对照

用法：python scripts/debug_docs.py d1
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from topicflow import cluster, config, pipeline, score as scoring, stages as staging  # noqa: E402
from topicflow.cards import build_cards, card_terms  # noqa: E402
from topicflow.embed import build_embedder  # noqa: E402
from topicflow.llm import build_client  # noqa: E402


def main():
    doc_id = sys.argv[1] if len(sys.argv) > 1 else "d1"
    beta = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0

    docs, segs, doc_ids, slices, by_doc = pipeline.load_data(config.DOCS_FILE, config.SEGS_FILE)
    texts = [s["text"] for s in segs]
    X = build_embedder(config.EMBEDDER, dim=config.EMBED_DIM).fit_transform(texts)
    k = 4
    assign, C = cluster.kmeans_cosine(X, k, seed=config.SEED)
    C = cluster.centroids_from_assign(X, assign, k)

    llm = build_client("mock")
    cards, _ = build_cards(segs, assign, X, C, llm, verbose=False)
    terms = {c["topic_id"]: card_terms(c) for c in cards}
    names = {c["topic_id"]: c["name"] for c in cards}

    S = scoring.score_matrix(X, C, segs, cards, lam=config.LAMBDA_HIT, verbose=False)
    hard = scoring.hard_assign(S)
    T = scoring.estimate_transition(hard, slices, k)
    post = scoring.forward_backward(S, T, slices, beta=beta)

    print("转移矩阵 P(i->j)：")
    for i in range(k):
        print("  " + " ".join(f"{v:.2f}" for v in T[i]), f"  <- {names.get(i)}")

    i = doc_ids.index(doc_id)
    s, e = slices[i]
    d = docs[doc_id]
    n = e - s

    gold = [0] * n
    for gi, g in enumerate(d["gold_sections"]):
        for p in range(g["start"], min(g["end"], n) + 1):
            gold[p - 1] = gi

    raw = S[s:e].argmax(axis=1)
    smo = post[s:e].argmax(axis=1)

    print(f"\n--- {doc_id} (n={n}) ---")
    print("gold 章节 :", gold, [g['heading'] for g in d['gold_sections']])
    print("原始 argmax:", list(map(int, raw)))
    print(f"平滑(beta={beta}) argmax:", list(map(int, smo)))

    labels = list(map(int, smo))
    st = staging.runs(labels)
    md = staging.min_duration(n, config.MIN_DUR_RATIO)
    print(f"min_duration={md}")
    st = staging.merge_short(st, post[s:e], md)
    st = staging.merge_by_words(st, terms, config.MERGE_JACCARD)
    print("阶段:", [(x["start"], x["end"], names.get(x["label"])) for x in st])

    for t in range(n):
        print(f"  S{t+1}  post={np.round(post[s+t],2)}  scores={np.round(S[s+t],2)}")


if __name__ == "__main__":
    main()
