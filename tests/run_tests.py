"""单元测试：指标与平滑

运行（在 topicflow/ 目录下）：
    python -m pytest tests -q        # 有 pytest 时
    python tests/run_tests.py        # 没有 pytest 时
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from topicflow import decode, metrics, score as scoring, stages as staging  # noqa: E402
from topicflow.text import hit_rate, normalize, tokens  # noqa: E402


def _eq(a, b, tol=1e-6):
    assert abs(a - b) < tol, f"{a} != {b}"


# ---------------------------------------------------------------- 文本
def test_normalize():
    assert normalize("Abc，dEf。") == "abcdef"
    assert normalize("") == ""


def test_tokens_no_single_char():
    t = tokens("术后转入ICU")
    assert "术后" in t and "转入" in t
    assert "术" not in t, "单字不应出现（噪声太大）"
    assert "icu" in t


def test_hit_rate():
    _eq(hit_rate("术前告知不充分", ["术前告知", "隐瞒"]), 0.5)
    _eq(hit_rate("完全无关的话", ["术前告知"]), 0.0)
    _eq(hit_rate("任意", []), 0.0)


# ---------------------------------------------------------------- 指标
def test_boundary_f1_exact():
    _eq(metrics.boundary_f1([3, 5, 7], [3, 5, 7], n_seg=8), 1.0)


def test_boundary_f1_tolerance():
    # 差 1 段也算命中
    _eq(metrics.boundary_f1([4, 6], [3, 5], n_seg=8, tol=1), 1.0)
    # 差 2 段不算
    _eq(metrics.boundary_f1([5], [3], n_seg=8, tol=1), 0.0)


def test_boundary_f1_empty():
    _eq(metrics.boundary_f1([], [], n_seg=5), 1.0)
    _eq(metrics.boundary_f1([2], [], n_seg=5), 0.0)


def test_pk_perfect():
    _eq(metrics.pk([3, 5], [3, 5], n_seg=8), 0.0)


def test_pk_wrong():
    assert metrics.pk([2], [6], n_seg=8) > 0


def test_ari_identical():
    a = [0, 0, 1, 1, 2, 2]
    _eq(metrics.ari(a, a), 1.0)


def test_ari_permuted_labels():
    # 标签换名不影响 ARI
    a = [0, 0, 1, 1, 2, 2]
    b = ["x", "x", "y", "y", "z", "z"]
    _eq(metrics.ari(a, b), 1.0)


def test_ari_single_cluster():
    a = [0] * 6
    b = [0, 0, 0, 1, 1, 1]
    assert metrics.ari(a, b) < 0.5


def test_label_match():
    assert metrics.label_match("入院与手术", "入院与手术") == 1.0
    assert metrics.label_match("入院·手术", "入院与手术") >= 0.5
    _eq(metrics.label_match("完全无关", "入院与手术"), 0.0)


# ---------------------------------------------------------------- 平滑
def test_transition_pooled():
    assign = np.array([0, 0, 1, 1])
    T = scoring.estimate_transition(assign, [(0, 4)], k=2, mode="pooled")
    # 3 对相邻，1 次变化 -> p=1/3
    _eq(float(T[0, 0]), 1 - 1 / 3, 1e-5)
    _eq(float(T[0, 1]), 1 / 3, 1e-5)
    _eq(float(T.sum(axis=1)[0]), 1.0, 1e-5)


def test_forward_backward_rows_sum_1():
    rng = np.random.default_rng(0)
    S = rng.normal(size=(6, 3)).astype(np.float32)
    T = np.full((3, 3), 0.1, dtype=np.float32)
    np.fill_diagonal(T, 0.8)
    post = scoring.forward_backward(S, T, [(0, 6)], beta=1.0)
    assert post.shape == (6, 3)
    for row in post:
        _eq(float(row.sum()), 1.0, 1e-5)


def test_forward_backward_follows_strong_signal():
    # 分数极强时，后验应当基本服从分数
    S = np.array([[5, 0], [5, 0], [0, 5], [0, 5]], dtype=np.float32)
    T = np.array([[0.9, 0.1], [0.1, 0.9]], dtype=np.float32)
    post = scoring.forward_backward(S, T, [(0, 4)], beta=5.0)
    assert list(post.argmax(axis=1)) == [0, 0, 1, 1]


# ---------------------------------------------------------------- 阶段
def test_runs():
    r = staging.runs([0, 0, 1, 1, 1, 2])
    assert [(x["start"], x["end"], x["label"]) for x in r] == [
        (1, 2, 0), (3, 5, 1), (6, 6, 2)
    ]


def test_min_duration_scales():
    assert staging.min_duration(8, 0.15) == 1
    assert staging.min_duration(15, 0.15) == 2
    assert staging.min_duration(30, 0.15) == 5


def test_merge_short():
    st = staging.runs([0, 1, 1, 1])           # [0]=1段, [1]=3段
    post = np.array([[0.9, 0.1]] + [[0.1, 0.9]] * 3, dtype=np.float32)
    merged = staging.merge_short(st, post, min_dur=2)
    assert len(merged) == 1 and merged[0]["n"] == 4


def test_emerging_fading():
    # 基于 lift，不是 0/1：a 在第一段突出、第二段掉下去 -> fading
    st = [
        {"n_char": 300, "lift": {"a": 2.0, "b": 1.8}},
        {"n_char": 300, "lift": {"a": 0.5, "b": 1.6, "c": 2.2}},
    ]
    out = staging.emerging_fading(st, too_short_chars=200)
    assert out[1]["emerging"] == ["c"], out[1]["emerging"]
    assert out[1]["fading"] == ["a"], out[1]["fading"]


def test_stage_lift_and_top_terms():
    segs = ["alpha beta alpha alpha", "gamma delta gamma"]
    stages = [
        {"start": 1, "end": 1, "label": 0},
        {"start": 2, "end": 2, "label": 0},
    ]
    terms = {0: ["alpha", "gamma"]}
    out = staging.stage_terms(stages, segs, terms)
    # 第一段 alpha 突出，第二段 gamma 突出
    assert "alpha" in out[0]["top_terms"], out[0]["top_terms"]
    assert "gamma" in out[1]["top_terms"], out[1]["top_terms"]


def test_recurring_topic_keeps_distinct_stages():
    segs = [(0, 1, 12), (2, 3, 6), (4, 5, 12)]
    gold = np.array([0, 0, 1, 1, 2, 2])
    pred = decode.stage_ids_from_segments(segs, 6)
    np.testing.assert_array_equal(pred, gold)
    _eq(metrics.ari(pred, gold), 1.0)
    topics = decode.labels_from_segments(segs, 6)
    np.testing.assert_array_equal(topics, [12, 12, 6, 6, 12, 12])
    _eq(metrics.ari(topics, gold), 4 / 9)


def test_shuffled_stage_ids_follow_units():
    from unittest.mock import patch
    from topicflow import pipeline

    stages = [{"start": 1, "end": 2}, {"start": 3, "end": 3}, {"start": 4, "end": 4}]
    segs = [(0, 1, 4), (2, 2, 7), (3, 3, 4)]
    with patch.object(np.random, "default_rng") as rng, \
            patch.object(decode, "dp_segment", return_value=segs):
        rng.return_value.permutation.return_value = np.array([2, 0, 3, 1])
        result = pipeline.run_shuffle(
            X=None, S=np.zeros((4, 8)), T=np.full((8, 8), 1 / 8), C=None,
            docs={1: {"gold_sections": stages}}, per_doc={1: {"stages": stages}},
            doc_ids=[1], doc_slices=[(0, 4)], k=8, lam=0,
            hybrid=True, zs_shuf={1: [3, 4]})
    # 同阶段的两个单元在原文中不再相邻，仍须共享编号。
    expected = metrics.ari(np.array([0, 2, 0, 1]), np.array([0, 0, 1, 2]))
    _eq(result["ours"]["ari_after"], round(expected, 4))


def test_tokens_english_stopword_and_stem():
    t = tokens("Criticized the policy")
    assert "the" not in t
    assert "criticiz" in t and "policy" in t


# ---------------------------------------------------------------- 跑
def main():
    fns = [(k, v) for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    ok = 0
    for name, fn in fns:
        try:
            fn()
            print(f"  PASS  {name}")
            ok += 1
        except AssertionError as e:
            print(f"  FAIL  {name}: {e}")
        except Exception as e:  # noqa: BLE001
            print(f"  ERROR {name}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(fns)} 通过")
    return 0 if ok == len(fns) else 1


if __name__ == "__main__":
    sys.exit(main())
