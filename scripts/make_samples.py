"""示例语料生成器

生成 6 篇中文文档，每篇 7-10 段，覆盖 4 个主题。
目的：让整条流水线能在没有任何外部依赖、没有 LLM key 的情况下跑通。

注意：这是**人造数据**，只用于打通流程和做单元验证，不能当实验结果。
"""

import json
import os
import random

TOPICS = {
    "Z1": {
        "label": "事件经过",
        "words": ["入院", "手术", "术后", "麻醉", "ICU", "病历记录", "转院", "签字"],
        "templates": [
            "{w1}于上午完成，{w2}过程顺利，术后转入ICU观察。",
            "病历记录显示，{w1}与{w2}均按流程执行，{w3}平稳。",
            "患者在{w2}后出现异常，医院安排转入ICU，并补记{w3}。",
        ],
    },
    "Z2": {
        "label": "质疑与争议",
        "words": ["质疑", "告知不充分", "隐瞒", "避重就轻", "说法不一", "追问", "无法接受"],
        "templates": [
            "家属提出{w1}，认为院方{w2}，多名网友{w3}。",
            "围绕{w1}的争议持续，家属表示{w2}，并追问{w3}。",
            "多名网友{w1}，指院方{w2}，家属仍然{w3}。",
        ],
    },
    "Z3": {
        "label": "官方回应",
        "words": ["情况说明", "符合规范", "核查", "已知风险", "声明", "答复"],
        "templates": [
            "院方发布{w1}，称诊疗过程{w2}，{w3}属已知风险。",
            "医院在{w1}中表示，相关操作{w2}，并{w3}。",
            "针对质疑，院方作出{w1}，并{w2}，同时{w3}。",
        ],
    },
    "Z4": {
        "label": "调查整改",
        "words": ["介入调查", "封存病历", "责令", "整改", "卫健委", "调查组", "追责"],
        "templates": [
            "卫健委{w1}，要求医院{w2}，并启动{w3}。",
            "调查组通报，管理存在瑕疵，已{w2}，同步{w3}。",
            "相关部门{w1}，对责任人{w2}，并{w3}。",
        ],
    },
}

# 每篇文档的主题序列（数字 1-4 对应 Z1-Z4）
DOC_TOPICS = {
    "d1": [1, 1, 2, 2, 3, 4, 4, 4],
    "d2": [1, 1, 2, 3, 2, 4, 4, 4],          # 含话题回归：Z2 -> Z3 -> Z2
    "d3": [1, 2, 2, 3, 3, 4, 4],
    "d4": [1, 1, 2, 2, 3, 3, 3, 2, 4, 4],    # 末尾再度回归
    "d5": [1, 1, 1, 2, 3, 4, 4, 4],
    "d6": [1, 2, 2, 2, 3, 3, 4, 4, 4],
}

# 每个文档的章节划分（粗于主题，模拟"一章里讲了两件事"）
# 标题故意写成"话题短语"而不是"事件经过"这种抽象词——真实维基标题也是这个风格，
# 这样「主题名 ↔ 标题」的匹配才有可比性。
DOC_SECTIONS = {
    "d1": [(1, 2, "入院与手术"), (3, 5, "争议与回应"), (6, 8, "调查与整改")],
    "d2": [(1, 2, "入院与手术"), (3, 5, "回应与质疑"), (6, 8, "调查与整改")],
    "d3": [(1, 1, "入院"), (2, 3, "质疑与争议"), (4, 5, "官方回应"), (6, 7, "调查整改")],
    "d4": [(1, 2, "入院与手术"), (3, 4, "质疑与争议"), (5, 7, "官方回应"), (8, 10, "后续处置")],
    "d5": [(1, 3, "入院与手术"), (4, 4, "质疑"), (5, 5, "官方回应"), (6, 8, "调查整改")],
    "d6": [(1, 1, "入院"), (2, 4, "质疑与争议"), (5, 6, "官方回应"), (7, 9, "调查整改")],
}

DATES = ["3月12日", "3月13日", "3月15日", "3月18日", "4月2日", "4月9日"]


def build_doc(doc_id: str, seed: int):
    rng = random.Random(seed)
    topic_seq = DOC_TOPICS[doc_id]
    segments = []
    for i, t in enumerate(topic_seq, start=1):
        key = f"Z{t}"
        spec = TOPICS[key]
        tpl = rng.choice(spec["templates"])
        w1, w2, w3 = rng.sample(spec["words"], 3)
        text = tpl.format(w1=w1, w2=w2, w3=w3)
        if rng.random() < 0.5:
            text = rng.choice(DATES) + "，" + text
        segments.append(
            {
                "doc_id": doc_id,
                "seg_id": i,
                "pos": i,
                "section_id": _section_of(doc_id, i),
                "n_char": len(text),
                "text": text,
            }
        )

    gold = [
        {"sec": idx, "start": s, "end": e, "heading": h, "is_template": h in ("事件经过", "各方回应")}
        for idx, (s, e, h) in enumerate(DOC_SECTIONS[doc_id], start=1)
    ]
    doc = {
        "doc_id": doc_id,
        "title": f"示例文档 {doc_id}",
        "n_seg": len(topic_seq),
        "n_char": sum(s["n_char"] for s in segments),
        "topic_of_seg": topic_seq,          # 仅供调试对照，评测不使用
        "gold_sections": gold,
    }
    return doc, segments


def _section_of(doc_id, pos):
    for idx, (s, e, h) in enumerate(DOC_SECTIONS[doc_id], start=1):
        if s <= pos <= e:
            return idx
    return len(DOC_SECTIONS[doc_id])


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(here, "data", "samples")
    os.makedirs(out_dir, exist_ok=True)

    docs, segs = [], []
    for i, doc_id in enumerate(sorted(DOC_TOPICS), start=1):
        d, s = build_doc(doc_id, seed=100 + i)
        docs.append(d)
        segs.extend(s)

    with open(os.path.join(out_dir, "docs.jsonl"), "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "segments.jsonl"), "w", encoding="utf-8") as f:
        for s in segs:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"写入 {len(docs)} 篇文档，{len(segs)} 个片段 -> {out_dir}")


if __name__ == "__main__":
    main()
