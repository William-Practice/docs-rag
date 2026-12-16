"""
bench/diag_bm25_lang.py — BM25 跨语言退化的机制判别（零 API 成本）

用法
    # 2311 块基线 + 官方 24 题（跨语言：中文题 → 英文文档）
    python bench/diag_bm25_lang.py

    # 60 题同语言侧做对照
    python bench/diag_bm25_lang.py \
        --config configs/v2_tier1_c1000.json \
        --eval-set eval/eval_set_v2_c1000.json

读数
    零分块占比高 → H1：正分块不足，零分块按语料下标升序占满前排（位置先验）
    中文块占比高 → H2：中文单字/二元组在中文笔记里大量命中，把错误语料顶到前排
"""
import argparse
import json
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_KB = os.path.dirname(_HERE)
sys.path.insert(0, _KB)

from config import RAGConfig                      # noqa: E402
from retriever import _bm25_index                 # noqa: E402

CJK = re.compile(r"[\u4e00-\u9fff]")
ASCII = re.compile(r"[A-Za-z0-9_./:@+-]+")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(_KB, "configs/v2_tier1.json"))
    ap.add_argument("--eval-set", default=os.path.join(_KB, "eval/eval_set_official.json"))
    ap.add_argument("--k", type=int, default=50)
    args = ap.parse_args()

    cfg = RAGConfig.from_json(args.config)
    store = cfg.store_path()
    if not os.path.exists(store):
        print(f"索引不存在：{store}")
        print("本脚本只读盘、不重建（不替你花 embedding 额度）")
        return 1
    with open(store, encoding="utf-8") as f:
        kb = json.load(f)                          # 直读，绝不触发 build_index
    chunks = kb["chunks"]
    meta = kb.get("meta") or {}
    print(f"索引 {len(chunks):,} 块 / corpus_fp={meta.get('corpus_fp')} / {store}")

    idx = _bm25_index(kb)
    cids = [c["chunk_id"] for c in chunks]
    is_zh = [len(CJK.findall(c.get("text", ""))) >= 20 for c in chunks]

    with open(args.eval_set, encoding="utf-8") as f:
        data = json.load(f)
    questions = data["questions"]
    print(f"题集 {len(questions)} 题 / corpus_fp={data.get('_corpus_fp')}")
    if data.get("_corpus_fp") != meta.get("corpus_fp"):
        print("⚠ 题集与索引的 corpus_fp 不一致：gold 可能对不上同一代语料")

    for ascii_only in (False, True):
        zero = zh = tot = hit = empty = 0
        for q in questions:
            query = " ".join(ASCII.findall(q["question"])) if ascii_only else q["question"]
            if not query.strip():
                empty += 1
            ranked = idx.rank(query, args.k)
            nz = sum(1 for _, s in ranked if s > 0)
            zero += len(ranked) - nz
            zh += sum(1 for i, _ in ranked if is_zh[i])
            tot += len(ranked)
            gold = set(q.get("gold") or [])
            hit += bool(gold & {cids[i] for i, _ in ranked[:10]})
        n = len(questions)
        note = f" · 空查询 {empty} 题" if empty else ""
        print(f"ascii_only={str(ascii_only):5} 零分块 {zero/tot:6.1%} · "
              f"中文块 {zh/tot:6.1%} · BM25 hit@10 {hit/n:.3f}{note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

