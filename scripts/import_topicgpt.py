"""把 TopicGPT 同学的输出转成我们的格式，并用「共用解码器」算 TopicGPT* 的分段指标

输入：.tools/gpt_output/output/assignment_corrected.jsonl
      {doc_id, seg_id(0基), text, id:"d{doc}-s{seg}", responses:"[1] Topic: 理由"}

产出：out_baselines/topicgpt/{topics.json, seg_scores.npz, metrics.json}
"""

import json
import os
import re
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from topicflow import decode, metrics, pipeline  # noqa: E402
from topicflow import score as scoring  # noqa: E402

BASE = _ROOT
SRC = os.path.join(os.path.dirname(BASE), ".tools", "gpt_output", "output",
                   "assignment_corrected.jsonl")
GEN1 = os.path.join(os.path.dirname(BASE), ".tools", "gpt_output", "output",
                    "generation_1.jsonl")
OUT = os.path.join(BASE, "out_baselines", "topicgpt")

PAT = re.compile(r"^\[(\d)\]\s*([^:\n]{1,40}?)\s*:", re.M)
GEN_PAT = re.compile(r"\[(\d)\]\s*([^:\n]{1,40}?):\s*([^\n]+)")


def load_descriptions():
    """generation_1 里带描述：{topic_name: 最长那条描述}"""
    desc = {}
    if not os.path.exists(GEN1):
        return desc
    for line in open(GEN1, encoding="utf-8"):
        o = json.loads(line)
        for m in GEN_PAT.finditer(o.get("responses") or ""):
            name, d = m.group(2).strip(), m.group(3).strip()
            if len(d) > len(desc.get(name, "")):
                desc[name] = d[:300]
    return desc


def main():
    docs, segs, doc_ids, slices, by_doc = pipeline.load_data(
        os.path.join(BASE, "data", "a2000", "docs.jsonl"),
        os.path.join(BASE, "data", "a2000", "segments.jsonl"))
    pos_of_uid = {s["uid"]: i for i, s in enumerate(segs)}

    rows = [json.loads(l) for l in open(SRC, encoding="utf-8")]
    print(f"assignment 行数 {len(rows)}")

    names, order = {}, []
    parsed = []
    for r in rows:
        got = [m.group(2).strip() for m in PAT.finditer(r.get("responses") or "")]
        got = [g for g in got if 0 < len(g) <= 40]
        for g in got:
            if g not in names:
                names[g] = len(names)
                order.append(g)
        parsed.append(got)

    K = len(order)
    n = len(segs)
    label_idx = np.full(n, -1, dtype=np.int32)
    score = np.zeros((n, K), dtype=np.float32)

    matched = 0
    for r, got in zip(rows, parsed):
        uid = f"{r['doc_id']}#{r['seg_id'] + 1}"     # 他们 0 基 → 我们 1 基
        i = pos_of_uid.get(uid)
        if i is None:
            continue
        matched += 1
        ids = [names[g] for g in got]
        if ids:
            label_idx[i] = ids[0]
            w = 1.0 / len(ids)
            for k in ids:
                score[i, k] = w
    empty = int((label_idx < 0).sum())
    print(f"匹配到 {matched}/{len(rows)} 段；主题 {K} 个；无标签 {empty} 段")

    os.makedirs(OUT, exist_ok=True)
    desc = load_descriptions()
    with open(os.path.join(OUT, "topics.json"), "w", encoding="utf-8") as f:
        json.dump([
            {"topic_id": names[t], "name": t,
             "description": desc.get(t, ""),
             "size": int((label_idx == names[t]).sum())}
            for t in order], f, ensure_ascii=False, indent=1)
    np.savez(os.path.join(OUT, "seg_scores.npz"),
             uids=np.array([s["uid"] for s in segs]),
             label=label_idx, score=score, topic_ids=np.arange(K))

    # --- 共用解码器：HMM 平滑 + DP（与我们主表同一套参数）
    T = scoring.estimate_transition(label_idx.astype(int), slices, K)
    beta = 2.0 / (float(score.std()) + 1e-6)
    post = scoring.forward_backward(score, T, slices, beta=beta)

    # 与主表一致的 bge 嵌入缓存（先篇内去均值）→ 边界先验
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

    res = {"method": "topicgpt*", "n_docs": len(docs), "n_seg": n, "K": K,
           "empty": empty,
           "boundary_f1": round(float(np.mean(f1s)), 4),
           "pk": round(float(np.mean(pks)), 4),
           "windowdiff": round(float(np.mean(wds)), 4),
           "ari": round(float(np.mean(aris)), 4),
           "mean_stages": round(float(np.mean(nstage)), 2)}
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
