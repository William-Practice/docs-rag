"""
eval/audit_misses.py — 召回失败归因（只花 query embedding 的钱）

回答 EXPERIMENTS.md §9 留下的问题：r50/t8 下仍进不来的那些目标，到底败在哪一类？

归因规则（阈值可调，默认 pool=50）：
  ok            最佳 gold 名次 ≤ pool
  boundary_split  gold 名次 > pool，但同源相邻块 ≤ 20  → 证据被切在块边界
  lexical_gap    向量 > pool，但 BM25 ≤ 20            → 词面信号还在，混合策略没接住
  semantic_gap   向量与 BM25 都很后                    → 语义/术语缺口，调参救不了

输出：控制台摘要 + eval/results/audit_<tag>.csv（逐目标一行，可复核）

用法：
    python eval/audit_misses.py                       # 60 题，全部目标
    python eval/audit_misses.py --only-multi          # 只看跨文档题
    python eval/audit_misses.py --eval-set eval/eval_set_official.json --tag official
    python eval/audit_misses.py --pool 50 --neighbor 2 --depth 200
"""

import argparse
import csv
import hashlib
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_KB = os.path.dirname(_HERE)
sys.path.insert(0, _KB)

from config import add_config_args, config_from_args  # noqa: E402
from embedding_utils import embed                      # noqa: E402
from retriever import _bm25_index, _vector_rank        # noqa: E402

from resolve_gold import _resolve_spec                 # noqa: E402


def _source_order(chunks: list[dict]) -> dict[str, list[int]]:
    """每篇内部按 offset 排序的下标序列，用于找相邻块。"""
    by_source: dict[str, list[tuple[int, int]]] = {}
    for i, c in enumerate(chunks):
        off = c.get("offset") or [0, 0]
        by_source.setdefault(c.get("source") or "", []).append((off[0], i))
    return {s: [i for _, i in sorted(v)] for s, v in by_source.items()}


def main():
    ap = argparse.ArgumentParser(description="召回失败归因")
    add_config_args(ap)
    ap.add_argument("--eval-set", default=os.path.join(_HERE, "eval_set_v2.json"))
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--pool", type=int, default=50, help="判定阈值：候选池大小")
    ap.add_argument("--neighbor", type=int, default=2, help="相邻块半径")
    ap.add_argument("--depth", type=int, default=200, help="排序深度（只看名次，不参与判定）")
    ap.add_argument("--only-multi", action="store_true", help="只看多目标（跨文档）题")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题，0 表示全部")
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    ap.add_argument("--no-cache", action="store_true", help="不读写 query 向量缓存")
    # gold 是按 configs/v2_tier1.json 的切分解析出来的，换配置就对不上
    ap.set_defaults(config=os.path.join(_KB, "configs", "v2_tier1.json"))
    args = ap.parse_args()

    cfg = config_from_args(args)
    from loader import build_index
    kb = build_index(cfg, verbose=False)
    chunks = kb["chunks"]
    if not chunks:
        raise SystemExit("索引为空：先跑 python loader.py --config <config>")

    id_to_idx = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    order = _source_order(chunks)

    with open(args.eval_set, encoding="utf-8") as f:
        qs = json.load(f)["questions"]
    qs = [q for q in qs if q.get("gold")]
    if args.only_multi:
        qs = [q for q in qs if q.get("targets")]
    if args.limit:
        qs = qs[:args.limit]

    print(f"语料 {len(chunks)} 块 · chunk_size={cfg.chunk_size} · "
          f"heading_aware={cfg.heading_aware} · 题 {len(qs)} 道", file=sys.stderr)

    bm25 = _bm25_index(kb)
    rows, counts = [], {"ok": 0, "boundary_split": 0, "lexical_gap": 0, "semantic_gap": 0}
    st_counts: dict[str, int] = {}

    # query 向量缓存：同一题集重跑不再花钱
    cache_path = os.path.join(args.out_dir, ".vec_cache.json")
    cache = {}
    if not args.no_cache and os.path.exists(cache_path):
        try:
            with open(cache_path, encoding="utf-8") as f:
                cache = json.load(f)
        except (json.JSONDecodeError, OSError):
            cache = {}

    def qvec(text: str) -> list[float]:
        if args.no_cache:
            return embed(text)
        key = hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
        if key not in cache:
            cache[key] = embed(text)
        return cache[key]

    for qi, q in enumerate(qs, 1):
        text = q["question"]
        q_vec = qvec(text)                          # 首次 1 次 API 调用，之后走缓存
        ranked = _vector_rank(text, chunks, q_vec=q_vec, top_n=args.depth, kb=kb)
        vrank = {i: r for r, (i, _) in enumerate(ranked, 1)}
        brank = {i: r for r, (i, _) in enumerate(bm25.rank(text, args.depth), 1)}

        # 用评测集里已经解析好的 gold，不要拿 specs 再解析一遍：
        # 再解析就是第二份判定逻辑，只要字段/归一化/章节名有一处不同，
        # 结果就是"全部 no_gold"，而 run_eval 用的是 gold，两边永远对不上。
        groups = q.get("_gold_groups") or [q.get("gold") or []]
        for ti, gids in enumerate(groups):
            ids = list(gids)
            status = q.get("gold_status") or "ok"
            st_counts[status] = st_counts.get(status, 0) + 1
            idxs = [id_to_idx[cid] for cid in ids if cid in id_to_idx]
            if ids and not idxs and status in ("ok", "wide", "partial"):
                status = "id_not_in_index"
            if not idxs:
                rows.append([q.get("id", qi), q.get("category", "-"), ti + 1,
                             status, 0, "", 9999, 9999, 9999, "no_gold"])
                continue

            best_i = min(idxs, key=lambda i: vrank.get(i, 10 ** 6))
            best_v = vrank.get(best_i, 10 ** 6)
            best_b = min(brank.get(i, 10 ** 6) for i in idxs)

            # 相邻块：同篇内 ±neighbor 个位置
            nb_best = 10 ** 6
            for gi in idxs:
                seq = order.get(chunks[gi].get("source") or "", [])
                try:
                    pos = seq.index(gi)
                except ValueError:
                    continue
                for d in range(1, args.neighbor + 1):
                    for p in (pos - d, pos + d):
                        if 0 <= p < len(seq):
                            nb_best = min(nb_best, vrank.get(seq[p], 10 ** 6))

            if best_v <= args.pool:
                verdict = "ok"
            elif nb_best <= 20:
                verdict = "boundary_split"
            elif best_b <= 20:
                verdict = "lexical_gap"
            else:
                verdict = "semantic_gap"
            counts[verdict] = counts.get(verdict, 0) + 1

            rows.append([q.get("id", qi), q.get("category", "-"), ti + 1, status,
                         len(idxs), ids[0] if len(idxs) == 1 else "|".join(map(str, ids)),
                         best_v, best_b, nb_best, verdict])

        if qi % 10 == 0:
            print(f"  … {qi}/{len(qs)}", file=sys.stderr)

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"audit_{args.tag}.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["qid", "category", "target", "gold_status", "n_gold",
                    "gold_ids", "vec_rank", "bm25_rank", "neighbor_rank", "verdict"])
        w.writerows(rows)

    print(f"\n目标总数 {len(rows)}    {counts}")
    print(f"gold 解析    {st_counts}")
    print(f"\n失败明细（> {args.pool}）：")
    print(f"  {'qid':>4} {'tgt':>3} {'vec':>6} {'bm25':>6} {'nb':>6}  {'gold':<16} verdict")
    for r in rows:
        if r[-1] != "ok":
            print(f"  {r[0]:>4} {r[2]:>3} {r[6]:>6} {r[7]:>6} {r[8]:>6}  {r[3]:<16} {r[-1]}")
    print(f"\n写出 {out}")
    if not args.no_cache:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f)


if __name__ == "__main__":
    main()
