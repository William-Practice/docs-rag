"""BM25 / hybrid 召回的离线自检，不调用 embedding 或 rerank API。"""

import os
import json
import sys

os.environ.setdefault("ZHIPU_API_KEY", "stub-for-offline-test")
_KB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _KB)
sys.path.insert(0, os.path.dirname(_KB))

import retriever  # noqa: E402
from config import DEFAULT_CONFIG  # noqa: E402


PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'✅' if cond else '❌'} {name}" + (f"   {detail}" if detail and not cond else ""))


def make_kb():
    texts = [
        "Kafka 副本通过 ISR 维护 Leader 和 Follower。",
        "MapReduce 在 mapred-site.xml 中设置 mapreduce.framework.name 为 yarn。",
        "Flink SQL 动态表会随着输入流持续更新。",
    ]
    return {"chunks": [
        {"chunk_id": i + 1, "text": text, "vec": [1.0, 0.0],
         "source": "s.md", "section": "§", "offset": [0, len(text)],
         "char_len": len(text)}
        for i, text in enumerate(texts)
    ]}


def main():
    kb = make_kb()
    cfg = DEFAULT_CONFIG.replace(retrieval_mode="bm25")

    def fail_embed(_query):
        raise AssertionError("BM25 不应调用 embedding")

    old_embed = retriever.embed
    retriever.embed = fail_embed
    try:
        out = retriever.recall("mapred-site.xml mapreduce.framework.name", kb,
                               recall_k=1, cfg=cfg)
        check("BM25 不调用 embedding 且命中标识符块", out and out[0]["chunk_id"] == 2,
              f"实际 {[c['chunk_id'] for c in out]}")
        out = retriever.recall("动态表", kb, recall_k=1, cfg=cfg)
        check("中文二元组可命中", out and out[0]["chunk_id"] == 3,
              f"实际 {[c['chunk_id'] for c in out]}")
        json.dumps(kb)
        check("倒排缓存不污染 kb 持久化结构", True)
    finally:
        retriever.embed = old_embed

    # 让向量只偏向第 1 块，hybrid 仍应把 BM25 的精确标识符候选纳入结果。
    retriever.embed = lambda _q: [1.0, 0.0]
    try:
        hybrid_cfg = DEFAULT_CONFIG.replace(retrieval_mode="hybrid")
        out = retriever.recall("mapred-site.xml", kb, recall_k=2, cfg=hybrid_cfg)
        ids = [c["chunk_id"] for c in out]
        check("hybrid RRF 保留 BM25 关键词候选", 2 in ids, f"实际 {ids}")
    finally:
        retriever.embed = old_embed

    print("\n" + "═" * 54)
    print(f"通过 {len(PASS)} / {len(PASS) + len(FAIL)}")
    if FAIL:
        print("失败：")
        for name in FAIL:
            print(f"  · {name}")
        return 1
    print("✅ 全部通过（未调用任何 API）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
