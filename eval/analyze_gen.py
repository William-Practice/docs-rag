"""拆解 run_gen.py 的 tok_cov：判断 0.424 是真缺失，还是分母太小造成的假象。"""
import csv
import statistics
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "eval/results/gen_c1000_t10.csv"
rows = list(csv.DictReader(open(path, encoding="utf-8")))
rows = [r for r in rows if (r.get("n_tok") or "").strip() and r["n_tok"] != ""]


def cov(r):
    return float(r["tok_cov"]) if r["tok_cov"] not in ("", "-") else 0.0


def nt(r):
    return int(r["n_tok"])


print(f"{path}")
print(f"有技术记号的题 {len(rows)} / {len(list(csv.DictReader(open(path, encoding='utf-8'))))}")
n = [nt(r) for r in rows]
c = [cov(r) for r in rows]
print(f"\nn_tok 分布  min={min(n)}  p25={statistics.quantiles(n, n=4)[0]:.0f}  "
      f"中位={statistics.median(n):.0f}  p75={statistics.quantiles(n, n=4)[2]:.0f}  max={max(n)}")
print(f"分母 ≤2 的题：{sum(1 for x in n if x <= 2)} 道（这类题的比值几乎没有信息量）")

hits = sum(round(cov(r) * nt(r)) for r in rows)
tot = sum(n)
print(f"\nmacro 平均（按题）{statistics.mean(c):.3f}")
print(f"micro 平均（按记号）{hits}/{tot} = {hits/tot:.3f}")

for lo, hi in ((1, 2), (3, 4), (5, 99)):
    sub = [r for r in rows if lo <= nt(r) <= hi]
    if sub:
        print(f"  n_tok {lo}-{hi if hi<99 else '∞'}: {len(sub):>2} 题  macro={statistics.mean([cov(r) for r in sub]):.3f}  "
              f"micro={sum(round(cov(r)*nt(r)) for r in sub)}/{sum(nt(r) for r in sub)}="
              f"{(sum(round(cov(r)*nt(r)) for r in sub)/sum(nt(r) for r in sub)):.3f}")

print("\n按类别：")
for cat in sorted({r["category"] for r in rows}):
    sub = [r for r in rows if r["category"] == cat]
    h = sum(round(cov(r) * nt(r)) for r in sub)
    t = sum(nt(r) for r in sub)
    print(f"  {cat:<12} n={len(sub):>2}  macro={statistics.mean([cov(r) for r in sub]):.3f}  micro={h}/{t}={h/t:.3f}")

print("\n分母 ≥5、覆盖率 ≤0.2 的题（这些才是真没用到记号，值得看答案）：")
flag = [r for r in rows if nt(r) >= 5 and cov(r) <= 0.2]
for r in sorted(flag, key=lambda x: -nt(x)):
    print(f"  Q{r['id']:<3} {r['category']:<11} n_tok={r['n_tok']:>3} cov={cov(r):.2f}  {r['question'][:30]}")
    if (r.get("answer") or "").strip():
        print("     ↳ " + r["answer"].strip().replace("\n", " ")[:260] + " …")

print("\n分母 ≥5 的题整体：")
sub = [r for r in rows if nt(r) >= 5]
h = sum(round(cov(r) * nt(r)) for r in sub)
t = sum(nt(r) for r in sub)
print(f"  n={len(sub)}  覆盖率 {h}/{t} = {h/t:.3f}")
