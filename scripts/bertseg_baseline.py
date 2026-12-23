#!/usr/bin/env python
"""BertSeg 基线（Modi/Solbiati et al. 2021）在我们段级数据上的复现。

原论文：Unsupervised Topic Segmentation of Meetings with BERT Embeddings (arXiv:2106.12978)
官方代码：github.com/gdamaskinos/unsupervised_topic_segmentation
  - 句级 RoBERTa (layer -2) 平均向量
  - 块比较（左右窗口 cosine）
  - 平滑 n=2 遍、窗口 s=1
  - depth score（左右最近的峰）
  - 阈值 0.6 * max(depth) 的局部极大值
  （会议时间 cap 在我们这里没有意义，去掉。）

适配点：
  - 单位用我们的 segment（不是 sentence）；
  - 窗口 k 在 dev 上扫（论文 k=15 是给长会议转写的，我们平均 17.8 段/篇）；
  - 用 roberta-base 的 hidden_states[-2]，attention mask 平均。

用法（先扫 dev，再跑 test）：
  python scripts/bertseg_baseline.py --data-dir data/a2000 --subset-dir data/a300 \
      --model roberta-base --sweep --ks 2,3,4,5 --thrs 0.5,0.6,0.7
  python scripts/bertseg_baseline.py --data-dir data/a2000 --subset-dir data/a1700 \
      --model roberta-base --k 3 --thr 0.6
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from topicflow import baselines, metrics, pipeline  # noqa: E402


def embed_roberta(texts, model_name, cache_dir, layer=-2, max_length=256, batch_size=32):
    import torch
    from transformers import AutoTokenizer, AutoModel

    h = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()[:16]
    tag = model_name.replace("/", "_").replace("\\", "_")
    path = os.path.join(cache_dir, f"emb_{tag}_{h}.npy")
    if os.path.exists(path):
        print(f"[embed] 命中缓存 {os.path.basename(path)}")
        return np.load(path)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=max_length,
                      return_tensors="pt")
            hs = model(**enc, output_hidden_states=True).hidden_states[layer]
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (hs * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            out.append(emb.cpu().numpy())
    X = np.concatenate(out, axis=0).astype(np.float32)
    os.makedirs(cache_dir, exist_ok=True)
    np.save(path, X)
    return X


def _smooth_series(x, passes=2, window=1):
    x = np.asarray(x, dtype=np.float64)
    for _ in range(passes):
        y = x.copy()
        for i in range(len(x)):
            lo = max(0, i - window)
            hi = min(len(x), i + window + 1)
            y[i] = x[lo:hi].mean()
        x = y
    return x


def _block_scores_local(V, k):
    """只在两侧窗口都完整的位置算块比较（对齐 BertSeg 原文；避免边缘伪峰）。"""
    n = len(V)
    Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    scores = []
    for i in range(k, n - k):
        L = Vn[i - k:i].mean(axis=0)
        R = Vn[i:i + k].mean(axis=0)
        scores.append(float(L @ R / (np.linalg.norm(L) * np.linalg.norm(R) + 1e-9)))
    return np.asarray(scores, dtype=np.float64)


def _depth_score(sim):
    """BertSeg 的 depth：左右最近的峰（不是两侧全局最大）。"""
    n = len(sim)
    d = np.zeros(n, dtype=np.float64)
    for i in range(1, n - 1):
        left = i - 1
        while left > 0 and sim[left - 1] > sim[left]:
            left -= 1
        right = i + 1
        while right < n - 1 and sim[right + 1] > sim[right]:
            right += 1
        d[i] = (sim[left] - sim[i]) + (sim[right] - sim[i])
    return d


def bertseg_bounds(V, k=3, smooth_passes=2, smooth_window=1, thr_ratio=0.6):
    n = len(V)
    if n <= 2 * k + 1:
        return []
    sim = _block_scores_local(V, k)
    sim = _smooth_series(sim, smooth_passes, smooth_window)
    dep = _depth_score(sim)
    mx = float(dep.max()) if len(dep) else 0.0
    if mx <= 0:
        return []
    thr = thr_ratio * mx
    b = []
    for t in range(1, len(dep) - 1):
        if dep[t] > thr and dep[t] >= dep[t - 1] and dep[t] >= dep[t + 1]:
            b.append(k + t + 1)     # 短数组下标 t -> gap i = k+t -> 1-based 边界 i+1
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(_ROOT, "data", "a2000"))
    ap.add_argument("--subset-dir", default=None,
                    help="只评这个数据目录的 doc（如 data/a300 / data/a1700）；默认全部")
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--cache-dir", default=os.path.join(_ROOT, "cache"))
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--thr", type=float, default=0.6)
    ap.add_argument("--smooth-passes", type=int, default=2)
    ap.add_argument("--smooth-window", type=int, default=1)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--ks", default="2,3,4,5")
    ap.add_argument("--thrs", default="0.5,0.6,0.7")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    docs, segs, doc_ids, slices, by_doc = pipeline.load_data(
        os.path.join(args.data_dir, "docs.jsonl"),
        os.path.join(args.data_dir, "segments.jsonl"))
    texts = [s["text"] for s in segs]
    print(f"[data] docs={len(doc_ids)} segs={len(segs)} ; embedding with {args.model}", flush=True)
    X = embed_roberta(texts, args.model, args.cache_dir)
    print(f"[embed] shape={X.shape}", flush=True)

    subset = None
    if args.subset_dir:
        subset = {json.loads(l)["doc_id"] for l in
                  open(os.path.join(args.subset_dir, "docs.jsonl"), encoding="utf-8")}

    def run(k, thr):
        bounds = []
        for did, (s, e) in zip(doc_ids, slices):
            if subset is not None and did not in subset:
                continue
            bounds.append(bertseg_bounds(X[s:e], k=k, smooth_passes=args.smooth_passes,
                                         smooth_window=args.smooth_window, thr_ratio=thr))
        ids = [d for d in doc_ids if (subset is None or d in subset)]
        sl = [(s, e) for d, (s, e) in zip(doc_ids, slices)
              if (subset is None or d in subset)]
        res = baselines.evaluate_boundaries(bounds, docs, ids, sl, metrics)
        res["mean_stages"] = round(float(np.mean([len(b) + 1 for b in bounds])), 2)
        return res, bounds, ids

    if args.sweep:
        ks = [int(x) for x in args.ks.split(",")]
        thrs = [float(x) for x in args.thrs.split(",")]
        rows = []
        for k in ks:
            for thr in thrs:
                res, _, _ = run(k, thr)
                rows.append((k, thr, res))
                print(f"k={k} thr={thr} -> {res}", flush=True)
        rows.sort(key=lambda x: -(x[2]["boundary_f1"] + x[2]["ari"]))
        print("\nbest (by F1+ARI):", rows[0][:2], rows[0][2])
        return

    res, bounds, ids = run(args.k, args.thr)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            for did, b in zip(ids, bounds):
                f.write(json.dumps({"doc_id": did, "boundaries": b}) + "\n")
        with open(args.out.replace(".jsonl", "_metrics.json"), "w", encoding="utf-8") as f:
            json.dump({"method": "bertseg", "model": args.model, "k": args.k,
                       "thr": args.thr, **res}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
