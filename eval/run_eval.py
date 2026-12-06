"""
eval/run_eval.py — 跑一组配置，算检索指标 + 延迟，落 CSV

指标（只报相对差异，不宣称绝对泛化性 —— 见 AGENTS.md §3.4 报告纪律）
    hit@10        向量召回前 10 里是否含任一 gold
    hit@topn      整条流水线最终 top_n 里是否含任一 gold
    MRR@topn      第一个 gold 的倒数名次（未命中记 0）
    latency       分段计时 + 总时长（rerank 关掉时 rerank=0）

用法
    python eval/run_eval.py                                   # 基线：rewrite on + rerank on
    python eval/run_eval.py --no-rerank  --tag rerank_off
    python eval/run_eval.py --no-rewrite --tag rewrite_off
    python eval/run_eval.py --chunk-size 256 --tag chunk256   # 需先建对应索引
"""

import argparse
import csv
import json
import os
import statistics
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_KB = os.path.dirname(_HERE)
sys.path.insert(0, _KB)

from config import DEFAULT_CONFIG, add_config_args, config_from_args  # noqa: E402


def pct(xs, p):
    if not xs:
        return 0.0
    s = sorted(xs)
    k = max(0, min(len(s) - 1, int(round((len(s) - 1) * p))))
    return s[k]


def append_summary(path: str, row: dict, fields: list[str]) -> None:
    """写一行汇总；旧表头缺列时按列名迁移（缺失列留空，标记为旧口径）"""
    old_header, old_rows = None, []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            rd = list(csv.reader(f))
        if rd:
            old_header, old_rows = rd[0], rd[1:]

    migrated = old_header is not None and old_header != fields
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(fields)
        if migrated:
            print(f"  ⚠ 旧 summary 表头已迁移（{len(old_rows)} 行），新增列留空表示旧口径")
            for r in old_rows:
                rec = dict(zip(old_header, r))
                w.writerow([rec.get(k, "") for k in fields])
        elif old_rows:
            w.writerows(old_rows)
        w.writerow([row[k] for k in fields])


def main():
    ap = argparse.ArgumentParser(description="RAG 检索评测")
    add_config_args(ap)
    ap.add_argument("--eval-set", default=os.path.join(_HERE, "eval_set_v2.json"))
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--no-rewrite", action="store_true", help="等价 --rewrite-mode off")
    ap.add_argument("--rewrite-mode", default=None,
                    choices=["off", "plain", "protected", "strict"])
    ap.add_argument("--decompose", action="store_true",
                    help="复合问题先拆成子问题，各自召回后用 RRF 融合")
    ap.add_argument("--max-sub", type=int, default=2, help="最多补几个子问题（原问题总是参与）")
    ap.add_argument("--top-n", type=int, default=None, help="最终保留条数（默认取 cfg.rerank_top_n）")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    # 当前唯一语料口径；不显式给 --config 时默认用它，避免误跑到 docs/ 小语料上
    ap.set_defaults(config=os.path.join(_HERE, os.pardir, "configs", "v2_tier1_c1000.json"))
    args = ap.parse_args()

    cfg = config_from_args(args)
    top_n = args.top_n if args.top_n is not None else cfg.rerank_top_n
    rw_mode = "off" if args.no_rewrite else (args.rewrite_mode or cfg.rewrite_mode)

    from loader import build_index
    from retriever import recall, recall_multi, _rerank, diversify
    from generator import rewrite_query, missing_terms, decompose_query
    from embedding_utils import embed

    kb = build_index(cfg, verbose=False)
    chunks = kb["chunks"]
    with open(args.eval_set, encoding="utf-8") as f:
        data = json.load(f)
    qs = [q for q in data["questions"] if q.get("gold")]
    if not qs:
        print("❌ 评测集没有 gold，先跑 eval/resolve_gold.py --write")
        return 1

    # gold 的 chunk_id 是按某一份索引算出来的。换了语料/切分就是另一套 id，
    # 指标会整片归零且看不出原因，所以在跑之前先验一遍。
    # 语料指纹比对：gold 是某一版切分算出来的，语料/切分变了 id 会变成"存在但指错块"，
    # 只查 id 在不在是查不出来的，必须比指纹。
    kb_fp = (kb.get("meta") or {}).get("corpus_fp")
    set_fp = data.get("_corpus_fp")
    if kb_fp and set_fp and kb_fp != set_fp:
        print(f"❌ 评测集 gold 由另一份语料解析（set {set_fp} ≠ 当前 {kb_fp}）")
        print("   先跑 python eval/resolve_gold.py --write 再评测，否则 id 会指向别的块")
        return 1

    have = {c["chunk_id"] for c in chunks}
    # 语料指纹相同不代表切分相同：c500 与 c1000 的 fp 完全一样，gold id 却指不同块。
    # 用索引签名（chunk_size/overlap/heading_aware）比对，不一致直接拒跑。
    sig = (kb.get("meta") or {}).get("index_signature") or {}
    set_sig = data.get("_index_signature")
    if set_sig and sig:
        diff = {k: (set_sig.get(k), sig.get(k)) for k in set_sig
                if set_sig.get(k) != sig.get(k)}
        if diff:
            print(f"❌ 评测集 gold 按另一套切分解析（{diff}）；先重跑 resolve_gold --write")
            return 1
    if not set_sig:
        print("⚠ 评测集没记录 _index_signature，切分不一致查不出来；"
              f"当前索引 chunk={cfg.chunk_size}/{cfg.chunk_overlap}", file=sys.stderr)

    miss = sum(1 for q in qs for g in q["gold"] if g not in have)
    total = sum(len(q["gold"]) for q in qs)
    if total and miss / total > 0.1:
        miss_ids = sorted({g for q in qs for g in q["gold"] if g not in have})[:8]
        print(f"❌ gold 对不上当前索引：{miss}/{total} 个 gold chunk_id 不存在"
              f"（索引 {len(have)} 块，chunk={cfg.chunk_size}，示例 {miss_ids}，"
              f"gold 最大 id={max((g for q in qs for g in q['gold']), default=0)}）"
              f"（索引只有 {len(chunks)} 块，配置 {cfg.kb_name} / {cfg.docs_dir}）")
        print("   多半是 --config 指错或语料变了；先跑 python eval/resolve_gold.py --config <同一配置>")
        return 1

    print(f"配置 tag={args.tag}  chunk={cfg.chunk_size} recall_k={cfg.recall_k} "
          f"top_n={top_n} rerank={'off' if args.no_rerank else 'on'} "
          f"rewrite={rw_mode} retrieval={cfg.retrieval_mode} rescue_k={cfg.rescue_k} "
          f"max_per_source={cfg.max_per_source}")
    print(f"索引 {len(chunks)} 块 / 题目 {len(qs)} 道\n")

    rows, lat = [], {"rewrite": [], "decompose": [], "embed": [], "scan": [], "rerank": [], "total": []}
    for i, q in enumerate(qs, 1):
        gold = set(q["gold"])
        t0 = time.perf_counter()

        t = time.perf_counter()
        query = rewrite_query(q["question"], cfg=cfg, mode=rw_mode) if rw_mode != "off" else q["question"]
        lost = missing_terms(q["question"], query) if rw_mode != "off" else []
        lat["rewrite"].append(time.perf_counter() - t)

        subs = [query]
        if args.decompose:
            t = time.perf_counter()
            extra = decompose_query(q["question"], cfg=cfg, max_sub=args.max_sub)
            lat["decompose"].append(time.perf_counter() - t)
            # 原问题**永远**在检索集里：子问题写坏时由它兜底，
            # 保证「分解」不会比「不分解」更差（RRF 只是往候选池里加，不会删掉原有命中）
            seen, merged_q = set(), []
            for s in [query] + extra:
                k = s.strip()
                if k and k not in seen:
                    seen.add(k); merged_q.append(k)
            subs = merged_q

        if args.decompose:
            t = time.perf_counter()
            recalled = recall_multi(subs, kb, recall_k=cfg.recall_k, cfg=cfg)
            lat["scan"].append(time.perf_counter() - t)
        else:
            # BM25 不需要 query embedding；hybrid/vector 则把 embedding 与本地扫描分开计时。
            qvec = None
            if cfg.retrieval_mode != "bm25":
                t = time.perf_counter()
                qvec = embed(query)
                lat["embed"].append(time.perf_counter() - t)
            else:
                lat["embed"].append(0.0)
            t = time.perf_counter()
            recalled = recall(query, kb, recall_k=cfg.recall_k, cfg=cfg, q_vec=qvec)
            lat["scan"].append(time.perf_counter() - t)

        t = time.perf_counter()
        if args.no_rerank:
            final = recalled[:top_n]
            applied = False
        else:
            depth = top_n * 3 if cfg.max_per_source else top_n
            final = _rerank(query, recalled, top_n=min(depth, len(recalled)), cfg=cfg)
            final = diversify(final, top_n, cfg.max_per_source)
            applied = bool(final) and all(c.get("rerank_applied") for c in final)
        lat["rerank"].append(time.perf_counter() - t)
        lat["total"].append(time.perf_counter() - t0)

        rec_ids = [c["chunk_id"] for c in recalled]
        fin_ids = [c["chunk_id"] for c in final]
        # 跨文档题：gold 由多个目标组成，额外统计"每个目标都被命中"（更严）
        groups = q.get("_gold_groups") or []
        all_targets = (all(any(cid in set(g) for cid in fin_ids[:top_n]) for g in groups)
                       if len(groups) > 1 else None)
        # hit@10 是**召回前缀**命中（衡量召回排序），hit@10_final 是精排后前 10 命中。
        # 两者不可互换：前者 0.717 后者 0.783 时说明"召不回但精排能补"并不成立，
        # 只是两个指标在量不同的东西。历史表里的 hit@10 一直是前者。
        hit10 = any(cid in gold for cid in rec_ids[:10])
        hit10_final = any(cid in gold for cid in fin_ids[:10])
        hit_n = any(cid in gold for cid in fin_ids[:top_n])
        rr = 0.0
        for r, cid in enumerate(fin_ids[:top_n], 1):
            if cid in gold:
                rr = 1.0 / r
                break

        rows.append({
            "id": q["id"], "category": q["category"], "question": q["question"],
            "n_gold": len(gold), "hit@10": int(hit10), "hit@10_final": int(hit10_final),
            "hit@topn": int(hit_n),
            "rr": round(rr, 4), "rerank_applied": int(applied), "n_lost_terms": len(lost),
            "all_targets": ("" if all_targets is None else int(all_targets)),
            "n_targets": len(groups),
            "n_sub": len(subs),
            "gold_ids": "|".join(map(str, sorted(gold))),
            "top_ids": "|".join(map(str, fin_ids[:top_n])),
            # 送进生成层的上下文体量：top_n 的代价只有在这里才看得见，
            # 只看 hit@topn 会以为"多送几条免费"。
            "ctx_chars": sum(len(c.get("text", "")) for c in final),
        })
        print(f"  [{i:>2}/{len(qs)}] Q{q['id']:<3} hit@10={int(hit10)} hit@{top_n}={int(hit_n)} "
              f"rr={rr:.2f}  {q['question'][:30]}")

    # ── 汇总 ──
    n = len(rows)
    m_hit10 = sum(r["hit@10"] for r in rows) / n
    m_hit10f = sum(r["hit@10_final"] for r in rows) / n
    m_hitn = sum(r["hit@topn"] for r in rows) / n
    m_mrr = sum(r["rr"] for r in rows) / n
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)

    print("\n" + "═" * 62)
    print(f"{args.tag:<22} recall@10={m_hit10:.3f}  hit@10={m_hit10f:.3f}  "
          f"hit@{top_n}={m_hitn:.3f}  MRR@{top_n}={m_mrr:.3f}")
    for cat, rs in sorted(by_cat.items()):
        print(f"  {cat:<12} n={len(rs):<3} hit@10={sum(x['hit@10'] for x in rs)/len(rs):.3f}"
              f"  hit@{top_n}={sum(x['hit@topn'] for x in rs)/len(rs):.3f}"
              f"  MRR={sum(x['rr'] for x in rs)/len(rs):.3f}")
    multi_rows = [r for r in rows if r["n_targets"] > 1]
    if multi_rows:
        cov = sum(r["all_targets"] for r in multi_rows) / len(multi_rows)
        print(f"  跨文档题全目标覆盖：{cov:.3f}（{len(multi_rows)} 题，n_targets>1）")
    ctx = [r["ctx_chars"] for r in rows]
    print(f"  上下文体量（中位）：{int(statistics.median(ctx))} 字符/题")
    lost_total = sum(r["n_lost_terms"] for r in rows)
    print(f"  改写丢失受保护词：{lost_total} 次")
    if not args.no_rerank:
        applied = sum(r["rerank_applied"] for r in rows)
        print(f"  rerank 实际生效：{applied}/{n}" + ("  ⚠ 有未生效的题" if applied < n else ""))

    print(f"\n{'阶段':<10}{'中位(s)':>9}{'P95(s)':>9}")
    for k in ("rewrite", "decompose", "embed", "scan", "rerank", "total"):
        if not lat.get(k):
            continue
        print(f"{k:<10}{statistics.median(lat[k]):>9.3f}{pct(lat[k], 0.95):>9.3f}")

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"{args.tag}.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n明细 → {out}")

    summary_path = os.path.join(args.out_dir, "summary.csv")
    fields = ["tag", "chunk_size", "recall_k", "top_n", "mode", "rescue_k", "rerank",
              "rewrite", "n", "hit@10", "hit@10_final", "hit@topn", "mrr", "ctx_chars_med", "corpus_fp",
              "p50_total_s", "p95_total_s"]
    fp = (kb.get("meta") or {}).get("corpus_fp") or ""
    row = {"tag": args.tag, "chunk_size": cfg.chunk_size, "recall_k": cfg.recall_k,
           "top_n": top_n, "mode": cfg.retrieval_mode, "rescue_k": cfg.rescue_k,
           "rerank": int(not args.no_rerank), "rewrite": int(not args.no_rewrite), "n": n,
           "hit@10": round(m_hit10, 4), "hit@10_final": round(m_hit10f, 4),
           "hit@topn": round(m_hitn, 4), "mrr": round(m_mrr, 4),
           "ctx_chars_med": int(statistics.median(ctx)),
           "corpus_fp": fp, "p50_total_s": round(statistics.median(lat["total"]), 4),
           "p95_total_s": round(pct(lat["total"], 0.95), 4)}
    append_summary(summary_path, row, fields)
    print(f"汇总 → {summary_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
