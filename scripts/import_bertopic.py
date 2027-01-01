"""把 BERTopic 同学的 grid 输出转成我们的格式，并用「共用解码器」算 BERTopic* 的分段指标

输入：.tools/bertopic_grid/TopicFlow_grid/runs/<run>.npz  （raw / assigned，逐行对应 A 原始 segments）
      .tools/bertopic_grid/TopicFlow_grid/runs/<run>.json  （terms：每簇 10 个代表词）

产出：out_baselines/bertopic/<run>/{topics.json, seg_scores.npz, metrics.json}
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
A_SEGS = os.path.join(os.path.dirname(BASE), "TopicFlow_A_数据与复现(1)", "data",
                      "segments.jsonl")
GRID = os.path.join(os.path.dirname(BASE), ".tools", "bertopic_grid", "TopicFlow_grid")
OUT = os.path.join(BASE, "out_baselines", "bertopic")


def load_a_order():
    """A 原始 segments.jsonl 的行序：返回每行的 uid（我们的 1 基 uid）。"""
    out = []
    with open(A_SEGS, encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            out.append(f"{s['doc_id']}#{s['seg_id'] + 1}")
    return out


def eval_run(run_name, docs, segs, doc_ids, slices, X):
    z = np.load(os.path.join(GRID, "runs", run_name + ".npz"))
    lab_a = z["assigned"]
    a_order = load_a_order()
    if len(a_order) != len(lab_a):
        raise SystemExit(f"长度不符 {len(a_order)} vs {len(lab_a)}")

    # A 行序 -> 我们的行序
    pos_of_uid = {s["uid"]: i for i, s in enumerate(segs)}
    n = len(segs)
    labels = np.full(n, -1, dtype=np.int32)
    for uid, lab in zip(a_order, lab_a):
        i = pos_of_uid.get(uid)
        if i is None:
            continue
        labels[i] = int(lab)

    K = int(labels.max()) + 1
    score = np.zeros((n, K), dtype=np.float32)
    ok = labels >= 0
    score[np.where(ok)[0], labels[ok]] = 1.0

    T = scoring.estimate_transition(labels.astype(int), slices, K)
    beta = 2.0 / (float(score.std()) + 1e-6)
    post = scoring.forward_backward(score, T, slices, beta=beta)

    f1s, pks, wds, aris, nstage = [], [], [], [], []
    for doc_id, (s, e) in zip(doc_ids, slices):
        d = docs[doc_id]
        n_d = e - s
        if X is not None:
            segs_dp = decode.decode_doc(post, X, s, e, penalty=10.0, alpha=8.0,
                                        prior="depth")
        else:
            logp = np.log(np.clip(post[s:e], 1e-12, 1))
            segs_dp = decode.dp_segment(logp, None, penalty=10.0, alpha=0.0)
        nstage.append(len(segs_dp))
        lab = decode.stage_ids_from_segments(segs_dp, n_d)
        gold_b = metrics.gold_boundaries(d["gold_sections"])
        pred_b = [i + 1 for i in range(1, n_d) if lab[i] != lab[i - 1]]
        f1s.append(metrics.boundary_f1(pred_b, gold_b, n_d))
        pks.append(metrics.pk(pred_b, gold_b, n_d))
        wds.append(metrics.windowdiff(pred_b, gold_b, n_d))
        aris.append(metrics.ari(lab, metrics.gold_partition(d, n_d)))

    out_dir = os.path.join(OUT, run_name)
    os.makedirs(out_dir, exist_ok=True)
    j = json.load(open(os.path.join(GRID, "runs", run_name + ".json"), encoding="utf-8"))
    terms = j.get("terms") or []
    with open(os.path.join(out_dir, "topics.json"), "w", encoding="utf-8") as f:
        json.dump([{"topic_id": i, "words": (t or [])[:10],
                    "size": int((labels == i).sum())} for i, t in enumerate(terms)],
                  f, ensure_ascii=False, indent=1)
    np.savez(os.path.join(out_dir, "seg_scores.npz"),
             uids=np.array([s["uid"] for s in segs]), label=labels,
             score=score, topic_ids=np.arange(K))
    res = {"method": "bertopic*", "run": run_name, "n_docs": len(docs),
           "n_seg": n, "K": K,
           "boundary_f1": round(float(np.mean(f1s)), 4),
           "pk": round(float(np.mean(pks)), 4),
           "windowdiff": round(float(np.mean(wds)), 4),
           "ari": round(float(np.mean(aris)), 4),
           "mean_stages": round(float(np.mean(nstage)), 2)}
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(run_name, json.dumps(res, ensure_ascii=False))
    return res


def main():
    runs = sys.argv[1:] or ["bge_42_auto"]
    docs, segs, doc_ids, slices, by_doc = pipeline.load_data(
        os.path.join(BASE, "data", "a2000", "docs.jsonl"),
        os.path.join(BASE, "data", "a2000", "segments.jsonl"))

    X = None
    cdir = os.path.join(BASE, "cache")
    for f in sorted(os.listdir(cdir)):
        if f.startswith("emb_BAAI_bge-base-en-v1.5_") and f.endswith(".npy"):
            X = np.load(os.path.join(cdir, f)).astype(np.float32)
            break
    if X is not None:
        for (s, e) in slices:
            X[s:e] = X[s:e] - X[s:e].mean(axis=0, keepdims=True)
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        nrm[nrm == 0] = 1
        X = X / nrm

    for r in runs:
        eval_run(r, docs, segs, doc_ids, slices, X)


if __name__ == "__main__":
    main()
