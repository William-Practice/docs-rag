"""打印一次检索的 top_n 明细：精排分、是否命中 gold、gold 与最高分的比值。

起因：`--min-score-ratio 0.5` 把 gold 一起滤掉了，`--top-n 3` 也把 gold 挤出去。
两次都指向同一个疑问 —— 精排到底把 gold 排到第几、分数差多少。
这里只调 rerank（不生成），一道题一次调用。

用法：
  python eval/show_scores.py --ids 42,58,59
  python eval/show_scores.py --ids 59 --top-n 10 --min-score-ratio 0.5
"""
import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_KB = os.path.dirname(_HERE)
sys.path.insert(0, _KB)

from config import add_config_args, config_from_args, RAGConfig   # noqa: E402
from loader import build_index                                     # noqa: E402
from retriever import search                                       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", default=os.path.join(_HERE, "eval_set_v2_c1000.json"))
    ap.add_argument("--ids", default="", help="逗号分隔，默认前 5 道")
    ap.add_argument("--top-n", type=int, default=10)
    ap.add_argument("--chars", type=int, default=50, help="每块预览字数")
    args = add_config_args(ap).parse_args()

    cfg = config_from_args(args, base=RAGConfig.from_json(
        args.config or os.path.join(_KB, "configs", "v2_tier1_c1000.json")))
    # 配置里原本 recall_k=10，与 top_n=10 相等 → 精排被短路，rr 全空。
    # 这里按已验证的 c1000 口径强制 50，短路时直接退出而不是给一份假数据。
    cfg = cfg.replace(recall_k=(args.recall_k or 50),
                      rerank_top_n=args.top_n,
                      retrieval_mode="hybrid")
    if cfg.recall_k <= cfg.rerank_top_n:
        print(f"❌ recall_k({cfg.recall_k}) <= top_n({cfg.rerank_top_n})：精排会短路，没有分数可看")
        return 1
    print(f"recall_k={cfg.recall_k} top_n={cfg.rerank_top_n} mode={cfg.retrieval_mode}")

    data = json.load(open(args.eval_set, encoding="utf-8"))
    qs = [q for q in data["questions"] if q.get("gold")]
    if args.ids:
        want = {int(x) for x in args.ids.replace(" ", "").split(",") if x}
        qs = [q for q in qs if int(q["id"]) in want]
    else:
        qs = qs[:5]

    kb = build_index(cfg, verbose=False)

    for q in qs:
        groups = q.get("_gold_groups") or [q["gold"]]
        gold_ids = {str(c) for g in groups for c in g}
        docs = search(q["question"], kb, cfg=cfg)
        print("=" * 74)
        print(f"Q{q['id']}  {q['question']}   [{q.get('category','')}]")
        print(f"gold = {sorted(gold_ids)}   返回 {len(docs)} 条")
        top = None
        for r, c in enumerate(docs, 1):
            s = c.get("rerank_score")
            s = float(s) if s is not None else None
            if r == 1:
                top = s
            hit = "★gold" if str(c.get("chunk_id")) in gold_ids else "     "
            ratio = f"{s / top:.2f}" if (s is not None and top) else "-"
            print(f"  {r:>2}. {hit} rr={s if s is not None else '-':<8} "
                  f"vs_top1={ratio:<5} {str(c.get('section',''))[:14]:<14} "
                  f"{str(c.get('chunk_id')):<5} {str(c.get('text',''))[:args.chars]}")
        # gold 到底在第几
        ranks = [r for r, c in enumerate(docs, 1) if str(c.get("chunk_id")) in gold_ids]
        print(f"  → gold 命中位置: {ranks if ranks else '未进 top_n'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
