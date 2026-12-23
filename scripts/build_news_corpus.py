"""从 THUCNews 社会新闻抓一批中文新闻，切段落，做成 TopicFlow 的语料格式

数据：Tongjilibo/THUCNews · 社会.jsonl（经 hf-mirror 读取，只取前 N 篇）
做法：标题+正文，正文按空行/换行切段落；短段合并；过滤太短/太长。
输出：topicflow/data/news/{docs.jsonl,segments.jsonl}
"""

import json
import os
import re
import sys
import urllib.request

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "topicflow"))

BASE = os.path.join(_ROOT, "topicflow")
DATA = os.path.join(BASE, "data", "news")
URL = ("https://hf-mirror.com/datasets/Tongjilibo/THUCNews/resolve/main/"
       + urllib.parse.quote("社会.jsonl")) if False else None


def fetch_lines(n_lines, max_bytes=40_000_000):
    import urllib.parse
    url = ("https://hf-mirror.com/datasets/Tongjilibo/THUCNews/resolve/main/"
           + urllib.parse.quote("社会.jsonl"))
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    lines = []
    with urllib.request.urlopen(req, timeout=120) as r:
        buf = b""
        total = 0
        while len(lines) < n_lines and total < max_bytes:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            total += len(chunk)
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if line.strip():
                    lines.append(line.decode("utf-8", "ignore"))
                    if len(lines) >= n_lines:
                        break
    return lines


def split_paragraphs(content):
    parts = re.split(r"[\r\n]+", content or "")
    out = []
    for p in parts:
        p = p.strip().strip("\u3000").strip()
        if len(p) < 20:
            continue
        out.append(p)
    return out


def main():
    n_articles = int(sys.argv[1]) if len(sys.argv) > 1 else 700
    print(f"抓取前 {n_articles} 篇（社会新闻）…")
    lines = fetch_lines(n_articles * 3)
    print(f"  拿到 {len(lines)} 行")

    docs, segs = [], []
    doc_id = 0
    for line in lines:
        if len(docs) >= n_articles:
            break
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            continue
        title = (o.get("title") or "").strip()
        content = o.get("content") or ""
        paras = split_paragraphs(content)
        if len(paras) < 4 or len(paras) > 40:
            continue
        total = sum(len(p) for p in paras)
        if total < 400 or total > 6000:
            continue
        doc_id += 1
        docs.append({"doc_id": doc_id, "title": title, "n_seg": len(paras),
                     "gold_sections": [], "source": "thucnews_society"})
        for i, p in enumerate(paras, start=1):
            segs.append({"doc_id": doc_id, "seg_id": i, "pos": i,
                         "section_id": 0, "text": p})

    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, "docs.jsonl"), "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(os.path.join(DATA, "segments.jsonl"), "w", encoding="utf-8") as f:
        for s in segs:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    lens = sorted(len(s["text"]) for s in segs)
    print(f"写入 {len(docs)} 篇 / {len(segs)} 段 -> {DATA}")
    print(f"段落长度 p50={lens[len(lens)//2]} max={lens[-1]}")
    print("样例标题:", [d["title"][:24] for d in docs[:5]])


if __name__ == "__main__":
    main()
