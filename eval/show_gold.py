"""把 gold 块原文和模型答案并排打出来。

用途：判断"答案没用到资料"到底是
  (a) 资料里有、模型没用  → 改 prompt
  (b) 资料本身就没写这段 → 语料覆盖问题，怪不到模型
不用调 API：gold 文本从本地索引里读，答案从 CSV 里读。
"""
import argparse
import csv
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_KB = os.path.dirname(_HERE)
sys.path.insert(0, _KB)

from config import RAGConfig            # noqa: E402
from loader import build_index          # noqa: E402


def main():
    # 本机 stdout 会被终端插件吞掉（见 EXPERIMENTS §9.6 的工程坑），诊断脚本一律走 stderr
    sys.stdout = sys.stderr
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="eval/results/gen_probe.csv")
    ap.add_argument("--eval-set", default="eval/eval_set_v2_c1000.json")
    ap.add_argument("--config", default="configs/v2_tier1_c1000.json")
    ap.add_argument("--ids", default="", help="逗号分隔，默认打全部")
    ap.add_argument("--chars", type=int, default=700, help="每块最多打多少字")
    args = ap.parse_args()

    answers = {r["id"]: r for r in csv.DictReader(open(args.csv, encoding="utf-8"))}
    data = json.load(open(args.eval_set, encoding="utf-8"))
    want = {int(x) for x in args.ids.replace(" ", "").split(",") if x} if args.ids else None

    cfg = RAGConfig.from_json(args.config)
    kb = build_index(cfg, verbose=False)
    id2text = {c["chunk_id"]: (c.get("source", "?"), c.get("text", "")) for c in kb["chunks"]}

    for q in data["questions"]:
        qid = str(q["id"])
        if want and int(qid) not in want:
            continue
        r = answers.get(qid)
        if not r:
            continue
        print("=" * 78)
        print(f"Q{qid}  {q['question']}   [{r.get('category','')}]  tok_cov={r.get('tok_cov','-')}")
        groups = q.get("_gold_groups") or [q.get("gold") or []]
        for gi, g in enumerate(groups, 1):
            for cid in g:
                src, text = id2text.get(cid, ("?", "（不在索引里）"))
                print(f"\n--- 目标{gi} gold 块 {cid}  ({src}) ---")
                print(text[: args.chars].replace("\n\n", "\n"))
        if (r.get("answer") or "").strip():
            print(f"\n>>> 模型答案（{len(r['answer'])} 字）")
            print(r["answer"].strip())
        else:
            print("\n>>> （CSV 里没存答案，跑时加 --save-answers）")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
