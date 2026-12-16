"""eval/audit_anchor.py — 错命中归因：证据没进来 / 进来了但块没对上 / 跨语种替代答案（零 API）"""
import csv, json, os, re, sys
_H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(_H))
from config import RAGConfig
CJK = re.compile(r"[\u4e00-\u9fff]")

def zh(t): return len(CJK.findall(t)) >= 20

def anchors(q):
    a = list(q.get("anchors") or [])
    for t in q.get("targets") or []: a += list(t.get("anchors") or [])
    return [x.lower() for x in a if x]

run = sys.argv[1]
cfg = RAGConfig.from_json(os.path.join(os.path.dirname(_H), "configs", "v2_tier1.json"))
kb = json.load(open(cfg.store_path(), encoding="utf-8"))
ch = {c["chunk_id"]: c for c in kb["chunks"]}
qs = {q["id"]: q for q in json.load(open(os.path.join(_H, "eval_set_official.json"), encoding="utf-8"))["questions"]}

cnt = dict.fromkeys(["gold", "same_src", "zh_anchor", "en_anchor", "true_miss"], 0)
rows = []
for r in csv.DictReader(open(run, encoding="utf-8")):
    gold = {int(x) for x in r["gold_ids"].split("|") if x}
    top = [int(x) for x in r["top_ids"].split("|") if x]
    gsrc = {ch[i]["source"] for i in gold if i in ch}
    if gold & set(top):
        cnt["gold"] += 1; rows.append([r["id"], r["category"], "gold", "", "", ""]); continue
    same = [(i, ch[i].get("section", "")) for i in top
            if ch[i]["source"] in gsrc]
    if same:
        cnt["same_src"] += 1
        rows.append([r["id"], r["category"], "same_src", same[0][0], "",
                     " / ".join(s[:28] for _, s in same)])
        continue
    a = anchors(qs.get(int(r["id"]), {}))
    v, at = "true_miss", ""
    for k, cid in enumerate(top, 1):
        t = ch[cid].get("text", "")
        if a and any(x in t.lower() for x in a):
            v, at = ("zh_anchor" if zh(t) else "en_anchor"), k; break
    cnt[v] += 1
    rows.append([r["id"], r["category"], v, at, "", "|".join(map(str, top))])

n = len(rows)
print(f"题数 {n} {cnt}")
print(f"id 口径 {cnt['gold']/n:.3f} ｜ +same_src {100*(cnt['gold']+cnt['same_src'])/n/100:.3f}"
      f" ｜ +same_src+zh {(cnt['gold']+cnt['same_src']+cnt['zh_anchor'])/n:.3f}")
for x in rows:
    if x[2] != "gold": print(f"  Q{x[0]:<3} {x[2]:<10} rank={x[3]:<4} {x[5][:60]}")
out = os.path.join(_H, "results", f"audit_anchor_{os.path.basename(run)[:-4]}.csv")
with open(out, "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows([["qid","category","verdict","rank","note","top_or_sec"]] + rows)
print(f"写出 {out}")
