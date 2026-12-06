"""
eval/audit_rerank.py — 第二阶段归因：池里的目标为什么掉出 top_n

第一阶段（audit_misses.py）测的是"召回能不能进池"。实测结果（v2 题集 34 个目标，
--pool 50）是 29 进池、2 个切分型、3 个词面型、0 个语义型 ——
也就是说这 5 个目标要么已经能用 BM25 排到 1–4 名，要么只有邻块排得靠前。

结论随之翻转：**问题不在召回，而在"进池之后"**。混合检索已经把 BM25 的头部结果
放进候选池，但这些块在 rerank-pro 的排序里被别的块挤到第 8 名以外；
或者候选池压根没接住（RRF 分数被摊薄到 50 名开外）。

本脚本把这一段单独测出来，每题一次 rerank 调用：
    池内名次 pool_rank  →  rerank 名次 rr_rank  →  与第 top_n 名的分数差 gap

判定：
    ok            gold 最终名次 ≤ top_n
    pool_miss     gold 连候选池都没进（回到第一阶段）
    rerank_drop   gold 在池里，但被 rerank 挤掉（gap 越小越接近临界）

用法：
    python eval/audit_rerank.py --only-multi --tag rr_multi
    python eval/audit_rerank.py --mode hybrid --recall-k 50 --rerank-top-n 8 --only-multi
"""

import argparse
import hashlib
import json
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_KB = os.path.dirname(_HERE)
sys.path.insert(0, _KB)

from config import add_config_args, config_from_args      # noqa: E402
from embedding_utils import embed                         # noqa: E402
from retriever import _call_rerank_api, _rank_indices     # noqa: E402

from resolve_gold import _resolve_spec                    # noqa: E402


def _key(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()


def _map_order(raw: list[dict], pool: list[dict]) -> list[tuple[int, float]]:
    """把 rerank 返回映射回**候选池下标**；找不到的丢弃而不是报错（诊断脚本不该因一条挂掉）

    服务端不一定回 index，且常把 document 截断后回显，所以按"归一化全文"匹配，
    再退一步按"归一化前缀"匹配。
    """
    by_text: dict[str, list[int]] = {}
    for i, c in enumerate(pool):
        by_text.setdefault(_key(c["text"]), []).append(i)
    out, seen = [], set()
    for item in raw:
        i = item.get("index")
        if i is not None:
            i = int(i)
            if not 0 <= i < len(pool):
                continue
        else:
            doc = _key(item.get("document") or "")
            bucket = by_text.get(doc)
            if not bucket:
                # 截断回显：用前缀在未消费的候选里找唯一命中
                hits = [j for j, c in enumerate(pool)
                        if _key(c["text"]).startswith(doc[:80]) and j not in seen]
                if len(hits) != 1:
                    continue
                bucket = [hits[0]]
            i = bucket.pop(0)
        if i in seen:
            continue
        seen.add(i)
        out.append((i, float(item.get("score") or 0.0)))
    return out


def main():
    ap = argparse.ArgumentParser(description="候选池 → rerank 阶段归因")
    add_config_args(ap)
    ap.add_argument("--eval-set", default=os.path.join(_HERE, "eval_set_v2.json"))
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--mode", choices=["vector", "bm25", "hybrid"], default=None,
                    help="候选池的召回方式；默认用配置里的 retrieval_mode")
    ap.add_argument("--pool", type=int, default=50, help="候选池大小（覆盖配置 recall_k）")
    ap.add_argument("--top-n", dest="top_n_override", type=int, default=8,
                    help="最终条数，判定阈值")
    ap.add_argument("--only-multi", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    ap.add_argument("--no-cache", action="store_true")
    ap.set_defaults(config=os.path.join(_KB, "configs", "v2_tier1.json"))
    args = ap.parse_args()

    cfg = config_from_args(args)
    mode = args.mode or cfg.retrieval_mode
    pool_n, top_n = args.pool, args.top_n_override

    from loader import build_index
    kb = build_index(cfg, verbose=False)
    chunks = kb["chunks"]
    if not chunks:
        raise SystemExit("索引为空：先跑 python loader.py --config <config>")
    id_to_idx = {c["chunk_id"]: i for i, c in enumerate(chunks)}

    with open(args.eval_set, encoding="utf-8") as f:
        qs = json.load(f)["questions"]
    qs = [q for q in qs if q.get("gold")]
    if args.only_multi:
        qs = [q for q in qs if q.get("targets")]
    if args.limit:
        qs = qs[:args.limit]

    print(f"语料 {len(chunks)} 块 · mode={mode} · pool={pool_n} · top_n={top_n} · "
          f"题 {len(qs)} 道", file=sys.stderr)

    cache_path = os.path.join(args.out_dir, ".vec_cache.json")
    cache: dict = {}
    if not args.no_cache and os.path.exists(cache_path):
        try:
            with open(cache_path, encoding="utf-8") as f:
                cache = json.load(f)
        except (json.JSONDecodeError, OSError):
            cache = {}

    def qvec(text: str) -> list[float]:
        if args.no_cache:
            return embed(text)
        k = hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
        if k not in cache:
            cache[k] = embed(text)
        return cache[k]

    rows = []
    for qi, q in enumerate(qs, 1):
        text = q["question"]
        ranked = _rank_indices(text, chunks, mode=mode, top_n=pool_n, kb=kb, q_vec=qvec(text))
        pool_ids = [i for i, _ in ranked]           # 池位置 → chunk 下标
        pool = [chunks[i] for i in pool_ids]
        pool_rank = {i: r for r, (i, _) in enumerate(ranked, 1)}

        # 一次拿全序，才能看到被 top_n 截掉的块的真实位置
        raw = _call_rerank_api(text, [c["text"] for c in pool], len(pool), cfg)
        order = [(pool_ids[p], s) for p, s in _map_order(raw, pool)]
        rr_rank = {i: r for r, (i, _) in enumerate(order, 1)}
        rr_score = {i: s for i, s in order}
        cutoff = order[top_n - 1][1] if len(order) >= top_n else 0.0
        if len(order) < len(pool):
            print(f"  ! Q{q.get('id', qi)} 映射 {len(order)}/{len(pool)}", file=sys.stderr)

        for ti, spec in enumerate(q.get("targets") or [q]):
            ids, status = _resolve_spec(chunks, spec)
            idxs = [id_to_idx[c] for c in ids if c in id_to_idx]
            if not idxs:
                rows.append([q.get("id", qi), q.get("category", "-"), ti + 1, status,
                             "", "", "", "", "no_gold"])
                continue
            in_pool = [i for i in idxs if i in pool_rank]
            if not in_pool:
                rows.append([q.get("id", qi), q.get("category", "-"), ti + 1, status,
                             9999, "", "", round(cutoff, 4), "pool_miss"])
                continue
            best_p = min(in_pool, key=lambda i: pool_rank[i])
            best_r = min(in_pool, key=lambda i: rr_rank.get(i, 10 ** 6))
            pr, rr = pool_rank[best_p], rr_rank.get(best_r, 10 ** 6)
            sc = rr_score.get(best_r, 0.0)
            verdict = "ok" if rr <= top_n else "rerank_drop"
            rows.append([q.get("id", qi), q.get("category", "-"), ti + 1, status,
                         pr, rr, round(sc, 4), round(cutoff, 4), verdict])
        if qi % 5 == 0:
            print(f"  … {qi}/{len(qs)}", file=sys.stderr)

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"audit_rerank_{args.tag}.csv")
    import csv
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["qid", "category", "target", "gold_status", "pool_rank",
                    "rr_rank", "rr_score", "cutoff", "verdict"])
        w.writerows(rows)

    tally = {}
    for r in rows:
        tally[r[-1]] = tally.get(r[-1], 0) + 1
    print(f"\n目标总数 {len(rows)}    {tally}")
    print(f"\n非 ok 明细：")
    print(f"  {'qid':>4} {'tgt':>3} {'pool':>5} {'rr':>4} {'score':>7} {'cut':>7}  verdict")
    for r in rows:
        if r[-1] != "ok":
            print(f"  {r[0]:>4} {r[2]:>3} {str(r[4]):>5} {str(r[5]):>4} "
                  f"{str(r[6]):>7} {str(r[7]):>7}  {r[-1]}")
    print(f"\n写出 {out}")
    if not args.no_cache:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f)


if __name__ == "__main__":
    main()
