"""
eval/run_gen.py — 生成层评测：答案到底覆盖了多少证据

为什么要有这一层
    检索已经到 hit@topn 0.967 / 跨文档覆盖 0.882，继续调检索的边际收益很小；
    而生成占全链路 67% 的时延、此前零指标。这里不引入人工评分，只用三件可复核的事：
      1) 上下文够不够 —— 每个 gold 目标是否真的进了送进模型的 top_n 条
      2) 答案覆盖 —— 每个目标的锚点词有没有出现在答案里（大小写不敏感）
      3) 成本 —— 答案字符数、生成耗时、总耗时

口径提醒
    anchors 是英文技术记号（commitSync / mapred-site.xml 之类），
    中文回答往往改写而不照抄，所以 anchor_cov 是**下界**，不是"答对了"的证明；
    它只用来区分"模型没写"和"模型压根没拿到资料"——后者由 ctx 部分单独给出。

用法
    python eval/run_gen.py --config configs/v2_tier1_c1000.json --top-n 10 --tag gen_c1000_t10
    python eval/run_gen.py --limit 10 --tag gen_smoke        # 先跑 10 题验通路
"""

import argparse
import csv
import json
import os
import re
import statistics
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_KB = os.path.dirname(_HERE)
sys.path.insert(0, _KB)

from config import add_config_args, config_from_args, RAGConfig   # noqa: E402
from generator import answer, answer_retry                                      # noqa: E402
from loader import build_index                                    # noqa: E402
from retriever import search                                      # noqa: E402


_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_.\-]{3,}")
# 全文口径：只认老词表。扩充后这些词在"资料未涉及 cost 配置"这类收尾句里也会命中，
# 实测 5/5 题被误判成推诿，所以全文保持窄口径以维持与历史数据的可比性。
_HEDGE = ("没提到", "没有提到", "未提及", "无法回答", "资料中没有")

# 头部口径（判定真假拒答用）：glm-4-air 会换说法（Q47"参考资料中未直接描述"），
# 窄词表抓不到，头部必须宽。只用于前 120 字，噪声天然低。
_HEDGE_HEAD = _HEDGE + ("未直接描述", "未涉及", "未提供", "未覆盖",
                        "未记录", "没有相关", "未说明")


def _norm(s: str) -> str:
    return s.lower().replace(" ", "").replace("\u3000", "")


def tech_tokens(gold_text: str, question: str) -> set[str]:
    """
    问题里没出现、但 gold 块里有的技术记号（命令行参数、配置键、类名、路径）。
    这类词回答时**几乎不会改写**（--to-earliest 写成"最早"就是错），
    比起 anchors 更能反映"答案到底用没用检索到的证据"：
    anchors 往往是题面里的主题词，答案里必然出现，覆盖恒为 1，量不出东西。
    """
    q_low = question.lower()
    return {t.lower() for t in _TOKEN.findall(gold_text) if t.lower() not in q_low}


def main():
    ap = argparse.ArgumentParser(description="生成层评测（答案覆盖 + 成本）")
    ap.add_argument("--eval-set", required=True,
                    help="必须显式指定；c1000 用 eval/eval_set_v2_c1000.json")
    ap.add_argument("--tag", default="gen")
    ap.add_argument("--top-n", type=int, default=10, help="送进模型的条数")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", help="只跑指定题号，逗号分隔，如 9,24,54")
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "results"))
    ap.add_argument("--save-answers", action="store_true", help="把完整答案也写进 CSV")
    # answer() 本身不改写（只 search+生成），这两个开关只为和 run_eval 命令行保持一致
    ap.add_argument("--no-rewrite", action="store_true", help="等价 --rewrite-mode off")
    ap.add_argument("--rewrite-mode", default=None,
                    choices=["off", "plain", "protected", "strict"])
    add_config_args(ap)
    ap.set_defaults(config=os.path.join(_KB, "configs", "v2_tier1_c1000.json"))
    args = ap.parse_args()

    # 本机实测 stdout 会被终端插件吞掉（ls、curl -w 都不可见，只有 stderr 可见），
    # 汇总行一旦滚过去就再也看不到。全部输出改走 stderr，CSV 不受影响。
    sys.stdout = sys.stderr
    # 注意：不要用 cfg.merged(RAGConfig(...))。merged 会把对方的**全部**字段叠上来，
    # 而 RAGConfig() 是带默认值的，chunk_size=500 会把配置文件里的 1000 顶掉，
    # 于是 build_index 认为签名变了、重新 embed 全语料（实测直接吃到 429）。
    # 只改这三个运行时参数，切分相关字段一律保持配置文件原样。
    # RAGConfig 是 frozen dataclass，只能用 replace 改；且只点明要改的三个字段，
    # 不要传整个 RAGConfig() 当 override —— 那样会把 chunk_size=500 顶掉配置里的 1000，
    # 索引签名随之变化、全语料重新 embed（实测直接吃到 429）。
    rw = "off" if args.no_rewrite else (args.rewrite_mode or "off")
    cfg = config_from_args(args).replace(recall_k=50, rerank_top_n=args.top_n,
                                         retrieval_mode="hybrid", rewrite_mode=rw)

    print(f"配置 chunk={cfg.chunk_size} overlap={cfg.chunk_overlap} "
          f"kb_name={cfg.kb_name} recall_k={cfg.recall_k} "
          f"top_n={cfg.rerank_top_n} mode={cfg.retrieval_mode} "
          f"rewrite={cfg.rewrite_mode} prompt={cfg.prompt_mode} "
          f"cap={cfg.max_answer_chars}", file=sys.stderr)

    kb = build_index(cfg, verbose=False)
    chunks = kb["chunks"]
    have_ids = {c["chunk_id"] for c in chunks}
    id2text = {c["chunk_id"]: c.get("text", "") for c in chunks}
    with open(args.eval_set, encoding="utf-8") as f:
        data = json.load(f)
    qs = [q for q in data["questions"] if q.get("gold")]
    if getattr(args, "ids", None):
        want = {int(x) for x in args.ids.replace(" ", "").split(",") if x}
        qs = [q for q in qs if int(q["id"]) in want]
        if not qs:
            print(f"❌ --ids 没匹配到任何题：{args.ids}", file=sys.stderr)
            return 1
    if args.limit:
        qs = qs[:args.limit]

    kb_fp = (kb.get("meta") or {}).get("corpus_fp")
    set_fp = data.get("_corpus_fp")
    print(f"语料 {len(kb['chunks'])} 块 · 题 {len(qs)} 道 · top_n={args.top_n}", file=sys.stderr)
    if kb_fp and set_fp and kb_fp != set_fp:
        print(f"❌ gold 与当前语料不一致（set {set_fp} ≠ 当前 {kb_fp}）；先 resolve_gold --write",
              file=sys.stderr)
        return 1
    set_sig = data.get("_index_signature")
    sig = cfg.index_signature()
    if not set_sig:
        print(f"❌ 评测集没记录切分签名，先跑 resolve_gold --eval-set {args.eval_set} "
              f"--config {args.config} --write", file=sys.stderr)
        return 1
    diff = {k: (set_sig.get(k), sig.get(k)) for k in sig if set_sig.get(k) != sig.get(k)}
    if diff:
        print(f"❌ gold 按另一套切分解析（{diff}）；先重跑 resolve_gold --write",
              file=sys.stderr)
        return 1
    print(f"✅ 切分签名一致 chunk={sig['chunk_size']}/{sig['chunk_overlap']}", file=sys.stderr)

    missing = sum(1 for q in qs for g in q["gold"] if g not in have_ids)
    if missing:
        print(f"❌ {missing} 个 gold chunk_id 不在索引里（切分变了？先重解析 gold）",
              file=sys.stderr)
        return 1

    rows, gen_s, tot_s = [], [], []
    for i, q in enumerate(qs, 1):
        groups = q.get("_gold_groups") or [q["gold"]]
        # 单目标题的 anchors 写在题目本身上（顶层 section/anchors），
        # 只有跨文档题才有 targets 数组；这里统一成 "每题一个 spec 列表"。
        specs = q.get("targets") or [q]
        t0 = time.perf_counter()
        docs = search(q["question"], kb, cfg=cfg)
        ctx_ids = [c["chunk_id"] for c in docs]
        t_gen = time.perf_counter()
        ans, _, retried = answer_retry(q["question"], docs, cfg=cfg)
        gen_s.append(time.perf_counter() - t_gen)
        tot_s.append(time.perf_counter() - t0)

        in_ctx = [any(cid in set(g) for cid in ctx_ids) for g in groups]
        body = _norm(ans)
        cov = []
        for gi, g in enumerate(groups):
            anchors = (specs[gi].get("anchors") if gi < len(specs) else None) or []
            if not anchors:
                cov.append(None)
                continue
            cov.append(1 if all(_norm(a) in body for a in anchors) else 0)
        valid = [c for c in cov if c is not None]
        anchor_cov = (sum(valid) / len(valid)) if valid else ""

        # 技术记号覆盖：只在"资料已给到"的目标上算，否则是在罚模型没看见的东西
        toks, hit_tok = set(), set()
        for gi, g in enumerate(groups):
            if not in_ctx[gi]:
                continue
            for cid in g:
                for t in tech_tokens(id2text.get(cid, ""), q["question"]):
                    toks.add(t)
                    if t in body:
                        hit_tok.add(t)
        tok_cov = round(len(hit_tok) / len(toks), 3) if toks else ""

        # 引用有效性：答案里写的"片段NNN"必须真在本次上下文里。
        # 实测 Q42 引了"片段1261"，而 1261 已被分数截断滤掉 —— 编号看着可核查，
        # 实际不存在。这种伪引用比答错更危险，判定完全客观。
        ctx_str = {str(c) for c in ctx_ids}
        cites = set(re.findall(r"片段\s*(\d+)", ans))
        bad_cites = sorted(x for x in cites if x not in ctx_str)

        # 答案里的技术记号有多少真在上下文里出现过 —— 客观的"编造检测"。
        # 伪引用只抓编号引错，这个抓"凭空冒出 --executor-memory"这类词。
        # 必须把 source（文件名）一起算进来：模型会在正文里引"（[spark/L29-… 片段1228]）"，
        # 文件名是真实出处但不属于块正文，漏掉它会把正确引用判成编造（实测 5 题被误伤）。
        ctx_text = "\n".join(str(c.get("source", "")) + "\n" + c["text"]
                             for c in docs).lower()
        q_low = q["question"].lower()
        ans_toks = {t.lower() for t in _TOKEN.findall(ans)}
        unsup = sorted(t for t in ans_toks if t not in ctx_text and t not in q_low)
        tok_support = (round(1 - len(unsup) / len(ans_toks), 3) if ans_toks else "")

        # 来源由程序按本次 docs 回填，不指望模型自报编号：
        # 上一轮它引了不在上下文里的"片段1261"，这一轮一个编号都不写。
        src_block = "\n".join(f"- {d.get('source','?')} 片段{d.get('chunk_id','?')}"
                              for d in docs)
        final_ans = ans if "来源：" in ans[-160:] else f"{ans}\n\n来源：\n{src_block}"

        rows.append({
            "id": q["id"], "category": q["category"], "question": q["question"],
            "n_targets": len(groups),
            "n_ctx_gold": sum(in_ctx), "all_ctx": int(all(in_ctx)),
            "anchor_cov": (round(anchor_cov, 3) if anchor_cov != "" else ""),
            "n_tok": len(toks), "tok_cov": tok_cov,
            "n_cite": len(cites), "bad_cite": len(bad_cites),
            "n_ans_tok": len(ans_toks), "tok_support": tok_support,
            "unsup_toks": ",".join(unsup[:12]),
            "bad_cite_ids": ",".join(bad_cites),
            "hedged": int(any(h in ans for h in _HEDGE)),
            # 全文任意位置出现"笔记里没提到"就算推诿，会把"X 没提到，但 Y 可见"这类
            # 半推诿的答案也算进去（Q56 1684 字仍被判推诿）。头部 120 字才是真拒答。
            "hedge_head": int(any(h in ans[:120] for h in _HEDGE_HEAD)),
            "retried": retried,
            "corpus_gap": int(bool(q.get("corpus_gap"))),
            "ans_chars": len(ans),
            "gen_s": round(gen_s[-1], 3), "total_s": round(tot_s[-1], 3),
            "answer": final_ans if args.save_answers else "",
        })
        print(f"  [{i:>2}/{len(qs)}] Q{q['id']:<3} ctx={sum(in_ctx)}/{len(groups)} "
              f"tok={tok_cov if tok_cov != '' else '-'} "
              f"anchor={anchor_cov if anchor_cov != '' else '-'} "
              f"cite={len(cites)}{'-BAD' if bad_cites else ''} "
              f"{'R ' if retried else '  '}"
              f"sup={tok_support if tok_support != '' else '-'}"
              f"{len(ans):>4}字 {gen_s[-1]:.2f}s  {q['question'][:26]}")

    n = len(rows)
    m_all = sum(r["all_ctx"] for r in rows) / n
    covs = [r["anchor_cov"] for r in rows if r["anchor_cov"] != ""]
    m_cov = statistics.mean(covs) if covs else 0.0
    print("\n" + "═" * 62)
    tok = [r["tok_cov"] for r in rows if r["tok_cov"] != ""]
    m_tok = statistics.mean(tok) if tok else 0.0
    hedged = [r["id"] for r in rows if r["hedged"]]
    hedged_head = [r["id"] for r in rows if r["hedge_head"]]
    # 真假拒答用客观事实切分，不靠人看：资料没给全（all_ctx=0）或题目标了 corpus_gap，
    # 拒答是诚实；资料给全了还拒答，才是模型漏用（假拒答）。
    refuse_fair = [r["id"] for r in rows if r["hedge_head"]
                   and (r["all_ctx"] == 0 or r.get("corpus_gap"))]
    refuse_unfair = [r["id"] for r in rows if r["hedge_head"]
                     and r["all_ctx"] == 1 and not r.get("corpus_gap")]
    bad = [r for r in rows if r["bad_cite"]]
    sup = [r["tok_support"] for r in rows if r["tok_support"] != ""]
    m_sup = statistics.mean(sup) if sup else 0.0
    weakest = sorted([r for r in rows if r["tok_support"] != ""],
                     key=lambda r: r["tok_support"])[:5]
    print(f"{args.tag:<20} 上下文全中={m_all:.3f}  锚点覆盖={m_cov:.3f}  "
          f"伪引用={len(bad)} 题  "
          f"技术记号覆盖={m_tok:.3f}  推诿(全文)={len(hedged)} 题 {hedged}  "
          f"拒答(头部)={len(hedged_head)} 题 合理{refuse_fair}/假拒答{refuse_unfair}  "
          f"技术词支持率={m_sup:.3f}  "
          f"答案中位={int(statistics.median([r['ans_chars'] for r in rows]))}字  "
          f"生成 p50={statistics.median(gen_s):.2f}s  总 p50={statistics.median(tot_s):.2f}s")
    print(f"   {'':<22} 支持率最低5题：{[(r['id'], r['tok_support']) for r in weakest]}")
    print(f"  兜底重试 {sum(r['retried'] for r in rows)} 题 "
          f"{[r['id'] for r in rows if r['retried']]}")
    print(f"  上下文没给全的题：{[r['id'] for r in rows if r['all_ctx'] == 0]}")

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"{args.tag}.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n明细 → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
