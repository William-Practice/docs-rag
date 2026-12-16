"""eval/audit_anchor.py — 错命中归因：证据没进来 / 进来了但块没对上 / 跨语种替代答案（零 API）

用法
    python eval/audit_anchor.py eval/results/official_hybrid_r10_t3.csv
    python eval/audit_anchor.py eval/results/official_r10_t3.csv --config configs/v2_tier1.json

判据
    gold        id 命中
    same_src    对的那篇已进 top-n（差在块/节选择，与语种无关）
    zh2/en      ≥2 个 anchors 命中：跨语种或跨篇的替代答案（较可信）
    zh1         只命中 1 个：可能只是顺带提到（水分在此）
    true_miss   三类都不成立
"""
import argparse
import csv
import json
import os
import re
import sys

_H = os.path.dirname(os.path.abspath(__file__))
_KB = os.path.dirname(_H)
sys.path.insert(0, _KB)

from config import RAGConfig  # noqa: E402

CJK = re.compile(r"[\u4e00-\u9fff]")


def is_zh(text: str) -> bool:
    return len(CJK.findall(text)) >= 20


def anchors_of(q: dict) -> list[str]:
    out = [a for a in (q.get("anchors") or []) if a]
    for t in q.get("targets") or []:
        out += [a for a in (t.get("anchors") or []) if a]
    return [a.lower() for a in out]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run_eval 产出的逐题 CSV")
    ap.add_argument("--config", default=os.path.join(_KB, "configs", "v2_tier1.json"))
    ap.add_argument("--eval-set", default=os.path.join(_H, "eval_set_official.json"))
    ap.add_argument("--out-dir", default=os.path.join(_H, "results"))
    args = ap.parse_args()

    cfg = RAGConfig.from_json(args.config)
    with open(cfg.store_path(), encoding="utf-8") as f:
        ch = {c["chunk_id"]: c for c in json.load(f)["chunks"]}
    with open(args.eval_set, encoding="utf-8") as f:
        qs = {q["id"]: q for q in json.load(f)["questions"]}

    keys = ["gold", "same_src", "zh1", "zh2", "en_anchor", "true_miss"]
    cnt = dict.fromkeys(keys, 0)
    rows, dangling = [], 0
    with open(args.run, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            gold = {int(x) for x in r["gold_ids"].split("|") if x}
            top = [int(x) for x in r["top_ids"].split("|") if x]
            dangling += sum(1 for i in top if i not in ch)   # 跨代 CSV 的护栏
            top_ok = [i for i in top if i in ch]
            if gold & set(top_ok):
                cnt["gold"] += 1
                rows.append([r["id"], r["category"], "gold", "", "", ""])
                continue
            gsrc = {ch[i]["source"] for i in gold if i in ch}
            same = [(i, ch[i].get("section") or "") for i in top_ok
                    if ch[i]["source"] in gsrc]
            if same:
                cnt["same_src"] += 1
                rows.append([r["id"], r["category"], "same_src", same[0][0], "",
                             " / ".join(s[:28] for _, s in same)])
                continue
            al = anchors_of(qs.get(int(r["id"]), {}))
            verdict, at = "true_miss", ""
            for rank, cid in enumerate(top_ok, 1):
                text = ch[cid].get("text") or ""
                hits = {a for a in al if a in text.lower()}
                if hits:
                    if is_zh(text):
                        verdict = "zh2" if len(hits) >= 2 else "zh1"
                    else:
                        verdict = "en_anchor"
                    at = rank
                    break
            cnt[verdict] += 1
            rows.append([r["id"], r["category"], verdict, at, "",
                         "|".join(map(str, top_ok))])

    n = len(rows)
    if not n:
        print("空结果：CSV 里没有可用行")
        return 1
    print(f"题数 {n}  {cnt}")
    if dangling:
        print(f"⚠ {dangling} 个 top id 不在索引里：run 与 --config 不是同一代语料")
    print(f"id 口径                      {cnt['gold'] / n:.3f}")
    print(f"＋同篇                       {(cnt['gold'] + cnt['same_src']) / n:.3f}")
    print(f"＋同篇＋跨语种(≥2 anchors)   "
          f"{(cnt['gold'] + cnt['same_src'] + cnt['zh2']) / n:.3f}")
    print(f"＋同篇＋跨语种(全)           "
          f"{(cnt['gold'] + cnt['same_src'] + cnt['zh1'] + cnt['zh2']) / n:.3f}")
    for x in rows:
        if x[2] != "gold":
            print(f"  Q{x[0]:<3} {x[2]:<10} rank={x[3]:<4} {str(x[5])[:60]}")

    out = os.path.join(args.out_dir, f"audit_anchor_{os.path.basename(args.run)[:-4]}.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(
            [["qid", "category", "verdict", "rank", "note", "top_or_sec"]] + rows)
    print(f"写出 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
