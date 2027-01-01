"""主流程：从两个 jsonl 一路跑到 out/ 下的所有产物

用法（在 topicflow/ 目录下）：
    python scripts/run_all.py                 # 离线 mock，默认参数
    python scripts/run_all.py --k 4           # 固定 K
    python scripts/run_all.py --llm deepseek  # 走真实 API（需要 key）
"""

import json
import os

import numpy as np

from . import (baselines, cluster, config, decode, metrics, relations,
               score as scoring, stages as staging)
from .cards import build_cards, card_terms, ground_rate
from .embed import build_embedder
from .llm import build_client


# ------------------------------------------------------------------ IO
def read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_data(docs_path, segs_path):
    """读两个 jsonl，按文档分组并给出切片。

    注意：这里用一次遍历建分组，不要写成对每篇文档扫一遍全部片段
    （2000 篇 × 35k 片段 = 7000 万次比较，会慢到几十秒）。
    """
    docs = {d["doc_id"]: d for d in read_jsonl(docs_path)}
    segs = read_jsonl(segs_path)
    for s in segs:
        # 全局唯一 id：证据、指标、下游都要靠它对齐
        s["uid"] = f"{s['doc_id']}#{s['seg_id']}"

    bucket = {}
    for s in segs:
        bucket.setdefault(s["doc_id"], []).append(s)

    order, slices, seg_by_doc = [], [], {}
    i = 0
    for doc_id in sorted(docs):
        rows = sorted(bucket.get(doc_id, []), key=lambda s: s["pos"])
        seg_by_doc[doc_id] = rows
        order.append(doc_id)
        slices.append((i, i + len(rows)))
        i += len(rows)

    # 按文档顺序重排，保证切片与顺序一致
    segs = [s for doc_id in order for s in seg_by_doc[doc_id]]
    return docs, segs, order, slices, seg_by_doc


def _load_zero_shot(files):
    """读零样本候选边界 jsonl（doc_id -> [边界位置(1-based)]）。"""
    if not files:
        return None
    out = {}
    for p in files:
        with open(p, encoding="utf-8") as f:
            for line in f:
                o = json.loads(line)
                out[o["doc_id"]] = o.get("boundaries", [])
    return out


# ------------------------------------------------------------------ 主流程
def run(llm_kind="mock", k=None, lam=None, do_shuffle=True, verbose=True,
        data_dir=None, do_baselines=True, seed=None, out_dir=None, embedder=None,
        zero_shot_files=None, hybrid_peff=None, shuffle_zero_shot_files=None):
    cfg = config
    lam = cfg.LAMBDA_HIT if lam is None else lam
    if seed is not None:
        cfg = _with_seed(cfg, seed)

    if data_dir:
        docs_path = os.path.join(data_dir, "docs.jsonl")
        segs_path = os.path.join(data_dir, "segments.jsonl")
    else:
        docs_path, segs_path = cfg.DOCS_FILE, cfg.SEGS_FILE

    docs, segments, doc_ids, doc_slices, seg_by_doc = load_data(docs_path, segs_path)
    texts = [s["text"] for s in segments]
    print(f"[data] {len(docs)} 篇文档，{len(segments)} 个片段")

    # ---- 混合模式：LLM 零样本候选边界
    zs = _load_zero_shot(zero_shot_files)
    zs_shuf = _load_zero_shot(shuffle_zero_shot_files)
    hybrid = zs is not None
    peff = cfg.HYBRID_PEFF if hybrid_peff is None else hybrid_peff
    if hybrid:
        print(f"[hybrid] 零样本候选 {len(zs)} 篇，peff={peff}"
              + ("（shuffle 候选已给）" if zs_shuf else ""))

    # ---- 向量
    emb = build_embedder(embedder or cfg.EMBEDDER, dim=cfg.EMBED_DIM,
                         model_name=cfg.EMBED_MODEL, offline=cfg.HF_OFFLINE)
    X = _embed_cached(emb, texts, cfg)
    print(f"[embed] backend={getattr(emb, 'name', '?')} shape={X.shape}")

    # 篇内去均值：每篇文档的片段都带着同一个"这篇在讲谁"的成分，
    # 它会把同一篇的所有片段拉到一起，把分段信号盖住。
    # 减掉篇内均值后，剩下的是"这一段在讲什么"的差异。
    if cfg.CENTER_BY_DOC:
        X = _center_by_doc(X, doc_slices)
        print("[embed] 已做篇内去均值")

    # ---- 聚类
    if k is None:
        print("[cluster] 选择 K:")
        k, k_table = cluster.choose_k(
            X, cfg.K_CANDIDATES, seed=cfg.SEED, max_sample=cfg.K_SAMPLE_MAX
        )
    else:
        k_table = []
    print(f"[cluster] K={k}")
    assign, C = cluster.kmeans_cosine(X, k, seed=cfg.SEED,
                                       n_init=getattr(cfg, "KMEANS_RESTARTS", 1))
    C = cluster.centroids_from_assign(X, assign, k)

    # ---- 主题卡
    llm = build_client(
        llm_kind,
        model=cfg.LLM_MODEL,
        base_url=cfg.LLM_BASE_URL,
        cache_dir=cfg.CACHE_DIR,
        temperature=cfg.LLM_TEMPERATURE,
        verbose=verbose,
    )
    print(f"[cards] llm={llm.name}")
    cards, _ = build_cards(
        segments, assign, X, C, llm,
        n_samples=cfg.N_SAMPLES_PER_CLUSTER, n_cand=cfg.N_CANDIDATES,
        verbose=verbose,
    )
    terms_by_label = {c["topic_id"]: card_terms(c) for c in cards}
    names = {c["topic_id"]: c["name"] for c in cards}

    # ---- 打分 + 平滑
    S = scoring.score_matrix(X, C, segments, cards, lam=lam, verbose=verbose)
    # 叠加词袋（hashing）余弦：语义向量 + 字面向量 两个视角的集成。
    # dev 上 w=0.2 时 F1 0.637→0.648、ARI 0.467→0.477（Pk/WD 略变差，但仍优于 TextTiling）。
    if getattr(cfg, "HASH_ENSEMBLE_W", 0.0):
        embh = build_embedder("hashing", dim=cfg.EMBED_DIM)
        Xh = _center_by_doc(embh.fit_transform(texts), doc_slices)
        Ch = cluster.centroids_from_assign(Xh, assign, k)
        S = S + cfg.HASH_ENSEMBLE_W * (Xh @ Ch.T).astype(np.float32)
        if verbose:
            print(f"  [score] 叠加 hashing 余弦 w={cfg.HASH_ENSEMBLE_W}")
    # 位置先验：主题在文档里的相对位置（History 靠前、Reception 靠后）
    if cfg.POS_PRIOR_GAMMA:
        S = _apply_position_prior(S, assign, doc_slices, k, cfg.POS_PRIOR_GAMMA)
    hard = scoring.hard_assign(S)
    T = scoring.estimate_transition(hard, doc_slices, k)
    # 温度：分数尺度因语料而异（哈希向量 ±0.3，bge 去均值后 ±0.2），
    # 固定 beta=1 会让后验趋于均匀，argmax 乱跳，阶段被 merge 成一坨。
    if isinstance(cfg.BETA, (int, float)):
        beta = float(cfg.BETA)
    else:
        beta = 2.0 / (float(S.std()) + 1e-6)
    if verbose:
        print(f"  [smooth] beta={beta:.2f}  score_std={float(S.std()):.3f}")
    post = scoring.forward_backward(S, T, doc_slices, beta=beta)

    # ---- 阶段
    all_stages, per_doc = {}, {}
    for doc_id, (s, e) in zip(doc_ids, doc_slices):
        if cfg.DECODER == "dp":
            if hybrid and doc_id in zs:
                # 只允许在 LLM 候选位置切；由我们的 HMM 后验 + 阶段代价取舍。
                logp = np.log(np.clip(post[s:e], 1e-12, 1.0))
                d = np.full(e - s, -1e9)
                for b in zs[doc_id]:
                    if 2 <= b <= e - s:
                        d[b - 1] = 1.0
                # 掩码靠 alpha*d 生效：allowed 位置每刀代价 = penalty - alpha = peff
                segs_dp = decode.dp_segment(logp, d, penalty=peff + 1.0, alpha=1.0)
            else:
                segs_dp = decode.decode_doc(post, X, s, e,
                                            penalty=cfg.DP_PENALTY, alpha=cfg.DP_ALPHA,
                                            prior=cfg.BOUNDARY_PRIOR)
            st = [{"start": a + 1, "end": b + 1, "label": c, "n": b - a + 1}
                  for a, b, c in segs_dp]
            labels = decode.labels_from_segments(segs_dp, e - s).tolist()
        else:
            labels = post[s:e].argmax(axis=1).tolist()
            st = staging.runs(labels)
            md = staging.min_duration(len(labels), cfg.MIN_DUR_RATIO)
            st = staging.merge_short(st, post[s:e], md)
            st = staging.merge_by_words(st, terms_by_label, cfg.MERGE_JACCARD)
        st = staging.stage_terms(st, [x["text"] for x in seg_by_doc[doc_id]], terms_by_label)
        st = staging.emerging_fading(st, cfg.TOO_SHORT_CHARS)
        for x in st:
            x["topic_name"] = names.get(x["label"], str(x["label"]))
        all_stages[doc_id] = st
        per_doc[doc_id] = {"posterior": post[s:e], "stages": st, "labels": labels}

    buckets = staging.corpus_buckets(all_stages, cfg.N_BUCKETS)

    # ---- 关系
    if cfg.REL_MODE == "none":
        edges = []
    else:
        edges = relations.extract(segments, post, cards, doc_slices, doc_ids,
                                  cfg.REL_MIN_SUPPORT, verbose=verbose)

    # ---- 指标
    uid2text = {s["uid"]: s["text"] for s in segments}
    report = evaluate(docs, per_doc, cards, n_seg_total=len(segments), uid2text=uid2text)

    # ---- 基线（TextTiling 等）
    base_report = {}
    if do_baselines:
        gold_counts = [len(docs[i]["gold_sections"]) - 1 for i in doc_ids]
        base_report = {
            "texttiling": baselines.evaluate_boundaries(
                baselines.texttiling(X, doc_slices), docs, doc_ids, doc_slices, metrics),
            "texttiling_oracle": baselines.evaluate_boundaries(
                baselines.texttiling_oracle(X, doc_slices, gold_counts),
                docs, doc_ids, doc_slices, metrics),
            "per_doc_kmeans": baselines.evaluate_boundaries(
                baselines.per_doc_kmeans(X, doc_slices, gold_counts, seed=cfg.SEED),
                docs, doc_ids, doc_slices, metrics),
            "random": baselines.evaluate_boundaries(
                baselines.random_bounds(doc_slices, gold_counts, seed=cfg.SEED),
                docs, doc_ids, doc_slices, metrics),
            "single_stage": baselines.evaluate_boundaries(
                baselines.single_stage(doc_slices), docs, doc_ids, doc_slices, metrics),
        }
        if verbose:
            print("  [baseline] " + "  ".join(
                f"{k2}={v['ari']:.3f}" for k2, v in base_report.items()))

    # ---- 乱序消融
    shuffle_report = None
    if do_shuffle:
        shuffle_report = run_shuffle(X, S, T, C, docs, per_doc, doc_ids,
                                     doc_slices, k, lam, beta=beta,
                                     terms_by_label=terms_by_label,
                                     zs_shuf=(zs_shuf if hybrid else None),
                                     hybrid=hybrid, peff=peff)

    # ---- 落盘
    out = out_dir or cfg.OUT_DIR
    os.makedirs(out, exist_ok=True)
    write_json(os.path.join(out, "cards.json"), cards)
    write_json(os.path.join(out, "edges.json"), edges)
    write_json(os.path.join(out, "buckets.json"), buckets)
    write_json(os.path.join(out, "metrics.json"),
               {"k": k, "k_table": k_table, "lambda": lam,
                "llm": llm.name,
                "hybrid": {"enabled": bool(hybrid), "peff": peff,
                           "n_docs_with_candidates": (len(zs) if hybrid else 0)},
                **report, "shuffle": shuffle_report,
                "baselines": base_report})

    with open(os.path.join(out, "stages.jsonl"), "w", encoding="utf-8") as f:
        for doc_id, st in all_stages.items():
            for x in st:
                f.write(json.dumps({
                    "doc_id": doc_id,
                    "stage": x["start"],
                    "segs": [x["start"], x["end"]],
                    "n_char": x["n_char"],
                    "topic_id": x["label"],
                    "topic_name": x["topic_name"],
                    "present": x["present"],
                    "emerging": x["emerging"],
                    "fading": x["fading"],
                    "too_short": x["too_short"],
                }, ensure_ascii=False) + "\n")

    np.savez_compressed(os.path.join(out, "traj.npz"), posterior=post,
                        score=S, transition=T)

    print_report(report, shuffle_report, cards, edges, buckets, base_report)
    return {"report": report, "shuffle": shuffle_report, "cards": cards,
            "edges": edges, "k": k, "baselines": base_report}


def _embed_cached(emb, texts, cfg):
    """向量缓存：按（模型名, 语料哈希）存盘，避免重复编码。"""
    import hashlib
    tag = getattr(emb, "model_name", getattr(emb, "name", "emb"))
    tag = str(tag).replace("/", "_").replace("\\", "_")
    h = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()[:16]
    path = os.path.join(cfg.ROOT, "cache", f"emb_{tag}_{h}.npy")
    if os.path.exists(path):
        import numpy as _np
        X = _np.load(path)
        # 注意：不要在缓存命中后再调 emb.fit(texts)——那会重新编码全量（68 分钟）。
        # 下游只用 X，不再调 transform，所以 mean 不需要。
        print(f"  [embed] 命中缓存 {os.path.basename(path)}")
        return X
    X = emb.fit_transform(texts)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        import numpy as _np
        _np.save(path, X)
    except Exception as e:  # noqa: BLE001
        print(f"  [embed] 缓存写入失败：{e}")
    return X

def _with_seed(cfg, seed):
    """返回一个副本，只改 SEED（用于多随机种子）。"""
    import types
    c = types.SimpleNamespace(**{k: getattr(cfg, k) for k in dir(cfg)
                                 if not k.startswith("__")})
    c.SEED = seed
    return c


def _center_by_doc(X, doc_slices):
    """每篇减自己的均值再归一化。"""
    Xc = X.copy()
    for (s, e) in doc_slices:
        Xc[s:e] = Xc[s:e] - Xc[s:e].mean(axis=0, keepdims=True)
    nrm = np.linalg.norm(Xc, axis=1, keepdims=True)
    nrm[nrm == 0] = 1.0
    return (Xc / nrm).astype(np.float32)


def _apply_position_prior(S, assign, doc_slices, k, gamma, sigma_min=0.12):
    """主题位置先验：S[i,c] += gamma * log N(pos_i ; mu_c, sd_c)。

    mu/sd 从当前聚类的硬分配估计（无监督）。维基章节通常有固定顺序：
    History/Early life 靠前，Reception/In popular culture 靠后。
    """
    pos_by_topic = [[] for _ in range(k)]
    for (s, e) in doc_slices:
        n = e - s
        for i in range(n):
            p = i / (n - 1) if n > 1 else 0.5
            pos_by_topic[assign[s + i]].append(p)
    mu = np.zeros(k)
    sd = np.full(k, 0.35)
    for c in range(k):
        arr = np.asarray(pos_by_topic[c])
        if len(arr) > 5:
            mu[c] = float(arr.mean())
            sd[c] = max(sigma_min, float(arr.std()))
    S2 = S.copy()
    for (s, e) in doc_slices:
        n = e - s
        for i in range(n):
            p = i / (n - 1) if n > 1 else 0.5
            lp = -0.5 * ((p - mu) / sd) ** 2 - np.log(sd)
            S2[s + i] = S[s + i] + gamma * lp
    return S2


# ------------------------------------------------------------------ 评测
def evaluate(docs, per_doc, cards, n_seg_total, uid2text=None):
    f1s, pks, wds, aris, lms = [], [], [], [], []
    n_sections = 0

    for doc_id, d in docs.items():
        st = per_doc[doc_id]["stages"]
        n = d["n_seg"]
        pred_b = metrics.doc_boundaries(st)
        gold_b = metrics.gold_boundaries(d["gold_sections"])

        f1s.append(metrics.boundary_f1(pred_b, gold_b, n, config.BOUNDARY_TOL))
        pks.append(metrics.pk(pred_b, gold_b, n))
        wds.append(metrics.windowdiff(pred_b, gold_b, n))

        # ARI：预测的分区 vs 章节分区
        pred_lab = np.zeros(n, dtype=int)
        for i, x in enumerate(st):
            pred_lab[x["start"] - 1 : x["end"]] = i
        gold_lab = metrics.gold_partition(d, n)
        aris.append(metrics.ari(pred_lab, gold_lab))

        # 标签匹配：每个章节的标题 vs 覆盖它最多的那个阶段的主题名
        # 模板标题（History / Career / Plot 之类）不参与——它们不是主题，算进去等于送分
        for g in d["gold_sections"]:
            if g.get("is_template"):
                continue
            seg_range = range(g["start"] - 1, min(g["end"], n))
            votes = {}
            for p in seg_range:
                lab = pred_lab[p]
                votes[lab] = votes.get(lab, 0) + 1
            if not votes:
                continue
            top = max(votes, key=votes.get)
            cid = st[top]["label"] if top < len(st) else 0
            lms.append(metrics.label_match(cards[cid]["name"], g["heading"]))
            n_sections += 1

    # 接地率 = 校验后留下的词 / 模型原始输出的词。
    # 只看留下来的词会恒等于 1（循环论证）；看原始输出才知道模型编了多少。
    n_raw = sum(int((c.get("stats") or {}).get("n_raw", 0)) for c in cards)
    n_kept = sum(int((c.get("stats") or {}).get("n_kept", 0)) for c in cards)
    gr = (n_kept / n_raw) if n_raw else 0.0

    return {
        "n_docs": len(docs),
        "n_segments": int(n_seg_total),
        "boundary_f1": round(float(np.mean(f1s)), 4),
        "pk": round(float(np.mean(pks)), 4),
        "windowdiff": round(float(np.mean(wds)), 4),
        "ari": round(float(np.mean(aris)), 4),
        "label_match": round(float(np.mean(lms)) if lms else 0.0, 4),
        "n_sections_scored": n_sections,
        "ground_rate": round(gr, 4),
        "n_terms_raw": n_raw,
        "n_terms_kept": n_kept,
    }





# ------------------------------------------------------------------ 乱序消融
def run_shuffle(X, S, T, C, docs, per_doc, doc_ids, doc_slices, k, lam,
                beta=1.0, terms_by_label=None, zs_shuf=None, hybrid=False, peff=None):
    """打乱每篇片段顺序，**完整重跑方法**（打分→平滑→切阶段），再映射回原位置。

    三条铁律（早期版本踩过坑）：
    1. 打乱那一路必须用**同一个 beta**。用默认 beta=1 会得到完全不同温度下的后验，
       两次结果不可比。
    2. 前后必须用**同一个口径**：都走「合并后的阶段」。否则 before 是阶段级、
       after 是 seg 级 argmax，F1 根本没在比同一件事。
    3. 顺序无关方法打乱后再映射回去，必须**严格逐位相同**——这是构造性质，
       不是经验发现，所以它同时也是一个自检。
    """
    rng = np.random.default_rng(config.SEED)
    acc = {k2: {"ari": [], "f1": []} for k2 in
           ("base", "ours", "free_before", "free_after")}

    for doc_id, (s, e) in zip(doc_ids, doc_slices):
        d = docs[doc_id]
        n = e - s
        gold_lab = metrics.gold_partition(d, n)
        gold_b = metrics.gold_boundaries(d["gold_sections"])

        # ---- 原顺序（阶段口径）
        st = per_doc[doc_id]["stages"]
        lab0 = _stage_labels(st, n)
        acc["base"]["ari"].append(metrics.ari(lab0, gold_lab))
        acc["base"]["f1"].append(
            metrics.boundary_f1(metrics.doc_boundaries(st), gold_b, n))

        # ---- 顺序无关对照（最近质心）
        free_lab = S[s:e].argmax(axis=1)
        acc["free_before"]["ari"].append(metrics.ari(free_lab, gold_lab))
        acc["free_before"]["f1"].append(
            metrics.boundary_f1(_bounds_of(free_lab), gold_b, n))

        # ---- 打乱
        perm = rng.permutation(n)

        # 顺序无关方法：打乱后逐位映射回来，必然与打乱前完全相同
        free_back = np.empty(n, dtype=int)
        free_back[perm] = free_lab[perm]
        acc["free_after"]["ari"].append(metrics.ari(free_back, gold_lab))
        acc["free_after"]["f1"].append(
            metrics.boundary_f1(_bounds_of(free_back), gold_b, n))

        # 我们的方法：在打乱后的序列上重跑「平滑 → 切阶段」
        post_shuf = scoring.forward_backward(S[s:e][perm], T, [(0, n)], beta=beta)
        if hybrid and zs_shuf is not None and doc_id in zs_shuf:
            logp = np.log(np.clip(post_shuf, 1e-12, 1.0))
            d = np.full(n, -1e9)
            for b in zs_shuf[doc_id]:
                if 2 <= b <= n:
                    d[b - 1] = 1.0
            segs_shuf = decode.dp_segment(
                logp, d, penalty=(peff if peff is not None else config.HYBRID_PEFF) + 1.0,
                alpha=1.0)
            lab_shuf = decode.stage_ids_from_segments(segs_shuf, n)
        elif config.DECODER == "dp":
            segs_shuf = decode.decode_doc(post_shuf, X[s:e][perm], 0, n,
                                          penalty=config.DP_PENALTY,
                                          alpha=config.DP_ALPHA,
                                          prior=config.BOUNDARY_PRIOR)
            lab_shuf = decode.stage_ids_from_segments(segs_shuf, n)
        else:
            st_shuf = staging.runs(post_shuf.argmax(axis=1).tolist())
            md = staging.min_duration(n, config.MIN_DUR_RATIO)
            st_shuf = staging.merge_short(st_shuf, post_shuf, md)
            if terms_by_label:
                st_shuf = staging.merge_by_words(st_shuf, terms_by_label,
                                                 config.MERGE_JACCARD)
            lab_shuf = _stage_labels(st_shuf, n)
        # 按乱序解码的阶段编号映射回原文，不能在恢复原序后重新分段。
        lab_back = np.empty(n, dtype=int)
        lab_back[perm] = lab_shuf

        acc["ours"]["ari"].append(metrics.ari(lab_back, gold_lab))
        acc["ours"]["f1"].append(
            metrics.boundary_f1(_bounds_of(lab_back), gold_b, n))

    m = {k2: {"ari": round(float(np.mean(v["ari"])), 4),
              "f1": round(float(np.mean(v["f1"])), 4)}
         for k2, v in acc.items()}
    return {
        "ours": {
            "ari_before": m["base"]["ari"], "ari_after": m["ours"]["ari"],
            "f1_before": m["base"]["f1"], "f1_after": m["ours"]["f1"],
        },
        "order_free": {
            "ari_before": m["free_before"]["ari"],
            "ari_after": m["free_after"]["ari"],
            "f1_before": m["free_before"]["f1"],
            "f1_after": m["free_after"]["f1"],
        },
        "beta": round(float(beta), 2),
    }


def _stage_labels(st, n):
    lab = np.zeros(n, dtype=int)
    for i, x in enumerate(st):
        lab[x["start"] - 1 : x["end"]] = i
    return lab


def _bounds_of(lab):
    return [i + 1 for i in range(1, len(lab)) if lab[i] != lab[i - 1]]


# ------------------------------------------------------------------ 打印
def print_report(report, shuffle, cards, edges, buckets, base_report=None):
    print("\n" + "=" * 66)
    print("结果汇总")
    print("=" * 66)
    print(f"  文档数            {report['n_docs']}")
    print(f"  片段数            {report['n_segments']}")
    print(f"  边界 F1           {report['boundary_f1']:.4f}")
    print(f"  Pk（越低越好）    {report['pk']:.4f}")
    print(f"  WindowDiff        {report['windowdiff']:.4f}")
    print(f"  ARI               {report['ari']:.4f}")
    print(f"  标签匹配率        {report['label_match']:.4f}  (n={report['n_sections_scored']})  （主题名 vs 章节标题；维基里两者粒度不同，见 README）")
    print(f"  接地率            {report['ground_rate']:.4f}"
          f"  (校验前 {report.get('n_terms_raw', 0)} 词 → 留下 {report.get('n_terms_kept', 0)} 词)")

    if base_report:
        print("-" * 66)
        print("基线对照（同一份数据、同一套指标）")
        print(f"  {'方法':<22}{'F1':>8}{'Pk':>8}{'WD':>8}{'ARI':>8}")
        rows = [("我们的方法", report)] + list(base_report.items())
        label = {"texttiling": "TextTiling", "texttiling_oracle": "TextTiling(oracle 数量)",
                 "per_doc_kmeans": "PerDocKMeans(oracle K)", "random": "Random",
                 "single_stage": "SingleStage"}
        for name, r in rows:
            nm = label.get(name, name)
            print(f"  {nm:<22}{r['boundary_f1']:>8.4f}{r['pk']:>8.4f}"
                  f"{r['windowdiff']:>8.4f}{r['ari']:>8.4f}")

    if shuffle:
        print("-" * 66)
        print("乱序消融")
        for name, key in (("我们的方法", "ours"), ("顺序无关对照", "order_free")):
            r = shuffle[key]
            da = r["ari_after"] - r["ari_before"]
            print(f"  {name:<12s} ARI {r['ari_before']:.4f} -> {r['ari_after']:.4f} "
                  f"({da:+.4f})   F1 {r['f1_before']:.4f} -> {r['f1_after']:.4f}")

    print("-" * 66)
    print("主题卡")
    for c in cards:
        nw = sum(len(c[f]) for f in ("core", "entity", "stance", "action"))
        print(f"  [{c['topic_id']:>2d}] {c['name']:<18s} size={c['size']:<4d} words={nw}")

    print("-" * 66)
    print("关系边")
    for line in relations.describe(edges, cards)[:10]:
        print("  " + line)
    if not edges:
        print("  （无。示例语料很小，线索词命中少是正常的）")

    print("-" * 66)
    print("语料级阶段词分布（前 2 个桶）")
    for b in buckets[:2]:
        tops = ", ".join(f"{t['term']}({t['doc_ratio']})" for t in b["terms"][:6])
        print(f"  桶{b['bucket']} n={b['n_docs']:<3d} {tops}")
    print()
