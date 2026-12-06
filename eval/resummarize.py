#!/usr/bin/env python3
"""从 gen_*.csv 重算汇总行（不调 API，不依赖终端滚动记录）。

用法：
    python eval/resummarize.py eval/results/gen_c1000_t10_air_retry.csv
    python eval/resummarize.py --dir eval/results          # 全部 gen_*.csv

为什么要它：run_gen.py 的汇总只打一次，终端滚上去就没了；而 CSV 里字段是全的，
任何时候都能重算。判读口径与 run_gen.py 保持一致，改口径时两处一起改。
"""
import argparse
import csv
import glob
import os
import statistics
import sys


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def mean(xs):
    return statistics.mean(xs) if xs else 0.0


# 与 run_gen.py 两套词表保持一致：
#   全文只认窄词表（宽词表会把"资料未涉及 X"的收尾句也算成推诿，实测 5/5 误判）
#   头部用宽词表（air 换了说法，"未直接描述"这类必须抓到）
HEDGE_WIDE = ("未直接描述", "未涉及", "未提供", "未覆盖", "未记录", "没有相关", "未说明")
HEDGE = ("没提到", "没有提到", "未提及", "无法回答", "资料中没有")
HEDGE_HEAD = HEDGE + HEDGE_WIDE


def head_refusal(ans, n=120):
    return any(h in (ans or "")[:n] for h in HEDGE_HEAD)


def med(xs):
    return statistics.median(xs) if xs else 0.0


def summarize(path):
    size = os.path.getsize(path)
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    print(f"── {path}  ({size} bytes, {len(rows)} 行)")
    if not rows:
        print("   ⚠ 文件为空或只有表头")
        return
    print(f"   列：{', '.join(rows[0].keys())}")

    ctx = [int(r["all_ctx"]) for r in rows if r.get("all_ctx") not in ("", None)]
    anchor = [fnum(r["anchor_cov"]) for r in rows if fnum(r["anchor_cov"]) is not None]
    tok = [fnum(r["tok_cov"]) for r in rows if fnum(r["tok_cov"]) is not None]
    chars = [fnum(r["ans_chars"]) for r in rows if fnum(r["ans_chars"]) is not None]
    gen = [fnum(r["gen_s"]) for r in rows if fnum(r["gen_s"]) is not None]
    tot = [fnum(r["total_s"]) for r in rows if fnum(r["total_s"]) is not None]

    tag = os.path.splitext(os.path.basename(path))[0]
    bad = [r["id"] for r in rows if r.get("bad_cite") not in ("", "0", None)]
    hedged = [r["id"] for r in rows if r.get("hedged") == "1"]
    # 兼容两种来源：run_gen 写的 hedge_head 列，或旧 CSV 只有 answer 列时现算
    heade = [r["id"] for r in rows
             if r.get("hedge_head") == "1" or (r.get("answer") and head_refusal(r["answer"]))]
    fair = [i for i in heade
            if any(r["id"] == i and (r.get("all_ctx") == "0" or r.get("corpus_gap") == "1")
                   for r in rows)]
    unfair = [i for i in heade if i not in fair]
    retried = [r["id"] for r in rows if r.get("retried") == "1"]
    miss = [r["id"] for r in rows if r.get("all_ctx") == "0"]

    print(f"   {tag:<22} 上下文全中={mean(ctx):.3f}  "
          f"锚点覆盖 均值={mean(anchor):.3f}/中位={med(anchor):.3f}  "
          f"技术记号覆盖={mean(tok):.3f}")
    print(f"   {'':<22} 伪引用={len(bad)} 题 {bad}  "
          f"推诿(全文)={len(hedged)} 题 {hedged}")
    print(f"   {'':<22} 拒答(头部)={len(heade)} 题 合理{fair}/假拒答{unfair}  "
          f"兜底重试={len(retried)} 题 {retried}")
    print(f"   {'':<22} 答案中位={int(med(chars))}字  生成 p50={med(gen):.2f}s  "
          f"总 p50={med(tot):.2f}s")
    sup = [fnum(r["tok_support"]) for r in rows if fnum(r.get("tok_support")) is not None]
    if sup:
        worst = sorted([r for r in rows if fnum(r.get("tok_support")) is not None],
                       key=lambda r: fnum(r["tok_support"]))[:5]
        print(f"   {'':<22} 技术词支持率={mean(sup):.3f}  "
              f"最低：{[(r['id'], r['tok_support'], r.get('unsup_toks', '')[:40]) for r in worst]}")
    print(f"   {'':<22} 上下文没给全：{miss}", flush=True)


def main():
    # 本机实测 stdout 被终端插件吞掉（curl 的 -w 与 ls 都不可见，只有 stderr 的进度条可见），
    # 所以这里把全部输出改走 stderr：不改用户的 shell 配置，也能看见结果。
    sys.stdout = sys.stderr
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="*", help="gen_*.csv 路径，可多个")
    ap.add_argument("--dir", default=os.path.join("eval", "results"))
    ap.add_argument("--all", action="store_true", help="把 --dir 下所有 gen_*.csv 都算一遍")
    a = ap.parse_args()

    paths = list(a.csv)
    if a.all and not paths:
        paths = sorted(glob.glob(os.path.join(a.dir, "gen_*.csv")))
        if not paths:
            print(f"⚠ {a.dir} 下没有 gen_*.csv（当前目录 {os.getcwd()}）")
            return 1
    if not paths:
        print("用法：python eval/resummarize.py eval/results/gen_xxx.csv")
        print(f"（{a.dir} 下现有：{[os.path.basename(p) for p in glob.glob(os.path.join(a.dir, '*.csv'))][:12]}）")
        return 2

    for p in paths:
        if not os.path.exists(p):
            print(f"⚠ 找不到 {p}（当前目录 {os.getcwd()}）")
            continue
        try:
            summarize(p)
        except Exception as e:
            print(f"⚠ {p} 解析失败：{type(e).__name__}: {e}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
