#!/usr/bin/env python3
"""给评测集里的题打 `corpus_gap` 标记（题在语料边界之外，拒答是诚实行为）。

用法：
    python eval/mark_gap.py --eval-set eval/eval_set_v2_c1000.json --ids 47
    python eval/mark_gap.py --eval-set eval/eval_set_v2_c1000.json --ids 47 --dry-run

为什么要它：Q47（spark 提交到 YARN 卡住）的 gold 块本身在上下文里（all_ctx=1），
但全语料 grep `卡住/卡死/ACCEPTED/executor-memory/内存不足/资源队列` 全部零命中。
靠 all_ctx 判不出"资料里没这件事"，只能靠题集上的显式标记；否则这类题会被算成
"假拒答"，把模型的诚实当成缺陷。

写回前自动备份到 <eval-set>.bak.<时间戳>
"""
import argparse
import json
import os
import shutil
import sys
import time


def main():
    sys.stdout = sys.stderr  # 本机 stdout 会被终端插件吞掉（EXPERIMENTS §9.6 工程坑）
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-set", required=True)
    ap.add_argument("--ids", required=True, help="逗号分隔，如 47 或 47,48")
    ap.add_argument("--clear", action="store_true", help="取消标记而不是打标")
    ap.add_argument("--note", default="", help="写进 corpus_gap_note 的一句说明")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    want = {int(x) for x in a.ids.replace(" ", "").split(",") if x}
    with open(a.eval_set, encoding="utf-8") as f:
        data = json.load(f)

    hit = []
    for q in data.get("questions", []):
        if int(q["id"]) in want:
            if a.clear:
                q.pop("corpus_gap", None)
                q.pop("corpus_gap_note", None)
            else:
                q["corpus_gap"] = True
                if a.note:
                    q["corpus_gap_note"] = a.note
            hit.append(int(q["id"]))

    missed = sorted(want - set(hit))
    print(f"改了 {hit}{'（已清除标记）' if a.clear else ''}")
    if missed:
        print(f"⚠ 题集里找不到：{missed}")
    if a.dry_run:
        print("（--dry-run，未写回）")
        return 0

    bak = f"{a.eval_set}.bak.{time.strftime('%Y%m%d%H%M%S')}"
    shutil.copy2(a.eval_set, bak)
    with open(a.eval_set, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"已写回 {a.eval_set}（备份 {os.path.basename(bak)}）")
    print("注意：已有 CSV 里没有 corpus_gap 列，判读旧结果时要手工把这几题算作"
          "'合理拒答'；想要自动分类得重跑一遍 run_gen。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
