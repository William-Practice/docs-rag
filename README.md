# 个人笔记 RAG 检索系统

> 31 篇个人工程笔记 + 17 篇版本固定官方资料 / 809,137 字符 / 2,311 块（个人笔记单独口径为 531 块），
> 5 层架构，纯 HTTP 调模型，**带可复现的检索评测与消融**。

一句话定位：这不是一个"我搭了个 RAG"的 demo，而是一个**能证伪自己的检索实验平台** ——
下面每条结论都有对应的跑批脚本、落盘结果和重跑次数。

---

## 先给结论（都是本项目实测，不是常识）

下表是 **60 题**口径（20 术语 / 20 跨文档 / 20 口语化）。早期的 20 题数字见下一节——两者差别很大，原因值得看。

| 结论 | 数字 | 依据 |
|---|---|---|
| **把题量从 20 扩到 60，指标大幅下降** | hit@10 `0.95 → 0.833`，最终 hit@3 `0.85 → 0.667`，MRR@3 `0.79 → 0.589` | `eval/results/summary.csv` |
| **Query 改写仍是负收益**，且慢一倍 | hit@10 `0.833 → 0.817`，hit@3 `0.667 → 0.633`，MRR `0.589 → 0.564`，耗时 `0.72 → 1.42 s` | 同上 |
| Rerank 是真收益，且让跨文档题翻倍 | MRR `0.433 → 0.589`（+0.156）；**跨文档全目标覆盖 `0.118 → 0.235`**；代价 `+0.42 s` | 同上 |
| **跨文档题：候选池与最终条数要一起放大** | 全目标覆盖 `0.235 → 0.706`（recall_k 10→50、top_n 3→8），代价 p50 `0.72 → 1.43 s` | 同上 |
| **覆盖的分水岭在 rerank** | 同样 r50/t8，关掉 rerank 覆盖回落到 `0.235`——余弦顺序永远把第二处事实压到第 12–50 名 | 同上 |
| ~~向量检索层不值得优化~~（后被推翻） | 531 块本地余弦扫描 32 ms = 全链路 **0.6%** | `bench/probe_baseline.py` |
| **语料涨到 2,311 块后，向量扫描变成 18.2%** | 0.147 s / 0.809 s；numpy 矩阵化后 0.005 s，**P50 0.809 → 0.624 s（−23%）**，指标逐位不变 | `eval/results/summary.csv` 的 `mixed_r10_t3` vs `mixed_r10_t3_numpy` |
| 生成是唯一的大头 | 占全链路 **67.1%**，吞吐 128 字符/秒 | 同上 |

两条当时很反直觉、后来被数据推着改主意的：

- 一开始判断"`glm-4v-flash` 是视觉模型、拿来做文本生成是选型错误，换 `glm-4-flash` 会更快"。
  实测 `glm-4-flash` 只有 **35 字符/秒**，是 `glm-4v-flash`（128 字符/秒）的 27% —— **选它是对的，但原代码没写清楚理由**。
- 一开始打算给向量检索加 `npy` 存盘和 numpy 矩阵化。531 块时测出这一层只占 0.1%，
  做完最多省 4 毫秒 —— 当时**取消**了。语料换成 48 篇 / 2,311 块后同一层涨到 **18.2%**
  （0.147 s），于是把它做了回来：行归一化矩阵存 `kb_store/<kb_name>.vec.npy`，
  检索走 mmap + 一次矩阵乘，扫描 0.147 s → **0.005 s**，全链路 P50 −23%，指标逐位不变。
  （numpy 可选：没装就自动退回纯 Python 循环，结果相同只是慢。）

> 优化的第一件事是确认瓶颈在哪，不是先把热门技术堆上去。

---

## 为什么改写是负收益（逐题查证过机制）

| 问题 | 改写后 | 后果 |
|---|---|---|
| `mapred-site.xml 里怎么让 MapReduce 跑在 YARN 上` | `mapreduce-site.xml ...` | **文件名被改错**，名次 9 → 未命中 |
| `配 SSH 免密登录，具体怎么操作` | `如何实现免密登录` | 丢掉 `SSH` 这个实体 |
| `偏移量重置到最早或者最新` | `重置方法是什么` | 丢掉具体目标 |
| `ISR 是什么` | `ISR（In-Sync Replicas）是什么` | 唯一变好的类型：展开缩写 |

> 上表的排名变化取自 **heading-aware 之前**的 457 块索引。换成按标题切分后，
> 改写造成的 `hit@10` 损失消失（拉平到 0.95），但 `hit@3` 与 `MRR` 仍低、耗时翻倍
> —— 切的块越干净，改写的伤害越小，但它始终没有正收益，所以默认仍然关闭。

即：**改写会动专有名词和标识符，而这些恰恰是技术笔记检索最有效的信号。**

为此实现了"关键词保护改写"（`generator.rewrite_query(mode=protected|strict)`）：
把问题里所有 ASCII token 当受保护词，改写后丢失就补回 / 整体退回原问题。

结果：**只修好一半。**

- ✅ `mapred-site.xml` 保住了，该题恢复命中（指标可证）
- ❌ 中文细节丢失（`最早或最新` → `重置方法`）token 保护覆盖不到
- ❌ 有一题保住 `SSH` 后名次仍从 9 掉到 11 —— 属于边缘排名抖动，不是实体丢失

结论：**默认关掉改写**。保护版保留为可选模式，边界写在代码注释里。

---

## 语料

| 目录 | 篇数 | 字符 |
|---|---|---|
| kafka | 12 | 56,231 |
| flink | 6 | 35,727 |
| hadoop | 4 | 28,518 |
| llm-dev | 4 | 28,217 |
| spark | 4 | 16,055 |
| zookeeper | 1 | 3,218 |
| **合计** | **31** | **167,966** |

切成 **531 块**（`chunk_size=500` / `overlap=50` / `heading_aware=True`），
块长 64 / 322 / 594（min / 中位 / max）。

每块存 `section`（块内第一个标题）与 `sections`（块内全部标题）。
100% 的块都有 section —— 因为有 119 块的短小节被合并进了相邻块，只记一个标题会让
"标题在块里但不在 section 上"，所以两个字段都存，gold 判定时按 `sections` 匹配。

语料是个人笔记，**不随仓库分发**。仓库里只有 `kb_corpus.manifest.json` ——
每篇的路径、sha256、字符数，没有内容。这样对外可以说清"用了什么"，但不泄露一个字。

想复现的话：

```bash
# 用你自己的 markdown 笔记（保持 <目录>/<子目录>/*.md 结构）
python tools/make_corpus.py --src ~/notes --dirs kafka flink hadoop spark
```

### 官方资料补充（本机快照）

个人笔记不是唯一信息源。为了让检索题同时覆盖“实践笔记”和“规范/参考文档”，仓库新增了
`configs/official_sources.json`：当前列出 17 个版本固定的官方页面，覆盖 Kafka、Flink、
Spark、Hadoop、ZooKeeper，以及 MCP 规范和 PEFT LoRA 参考。每条来源都固定到发布 tag 或日期
版本，禁止跟踪 `main`/`master`；正文只写入被 gitignore 的 `kb_corpus/official/`，不进入公开仓库。
Spark Structured Streaming 使用 Spark 官方 4.3.0 文档站页面，因为该版本已将指南拆成多个页面。

网络可用时，用下面的命令冻结官方资料并生成哈希清单：

```bash
KB=/data/Projects/GLMModelsDemo/knowledge_base
$KB/../helloGLM/bin/python $KB/tools/make_official_corpus.py --validate-only
$KB/../helloGLM/bin/python $KB/tools/make_official_corpus.py
```

输出的 `official_corpus.manifest.json` 只包含 URL、revision、原文/规范化文本 sha256、字符数
和敏感词计数，不包含正文。抓取失败时脚本不会留下半套快照；恢复网络后可用 `--force` 只替换
`kb_corpus/official/`。官方资料加入后，必须重新建索引并重新解析 gold chunk；README 中现有
60 题结果仍严格对应 31 篇个人笔记，不能与混合语料结果混报。

> 口径现状（2026-11-22）：`docs_dir=kb_corpus` 的 glob 是递归的，`official/` 就在这个目录下，
> 所以 `configs/v2_tier1.json` 现在实际构建的是 **48 篇 / 2,311 块**的混合索引，
> `kb_store/notes_v2.json` 也已经是这一版。531 块那一版只能用不含 `official/` 的临时快照重建；
> 上表 0.833/0.667/0.589 等数字属于 531 块口径，不与下面的混合语料数字横比。

**只有一个语料口径。** 2026-11-18 `official/` 落入 `kb_corpus/` 之后，之前的
`configs/official_mix.json` 与 `v2_tier1.json` 指向的语料完全相同（48 篇 / 2,311 块），
只差持久化文件名，属于重复配置，已在 2026-11-22 删除。现在统一用：

```bash
python loader.py --config configs/v2_tier1.json          # kb_name=notes_v2
python eval/run_eval.py --config configs/v2_tier1.json --no-rewrite \
    --retrieval-mode hybrid --tag <tag>
```

历史 `official_mix*` 结果行里的 tag 保留原名，便于对照，但它们与 `notes_v2` 跑的是同一份语料。

---

## 架构

```
① config.py     参数集中管理（frozen dataclass），支持 --config JSON 与 CLI 单项覆盖
② loader.py     加载 → 切分（带 source/section/spans/offset）→ 向量化 → 持久化
③ retriever.py  向量 / BM25 召回 TopK →（可选 RRF 混合）→ rerank 精排 TopN
④ generator.py  Query 改写（4 种模式）+ Prompt 拼接 + 生成
⑤ api.py        FastAPI：/ask + /health
```

模型全部走智谱开放平台，纯 `urllib` + `json`，**不依赖 LangChain / Chroma**：
`embedding-2`（1024 维）/ `rerank-pro` / `glm-4v-flash`。

不用框架是刻意的 —— 能讲清 embedding 和 rerank 的原始协议，比会调包有用。

---

## 快速开始

```bash
pip install fastapi uvicorn
export ZHIPU_API_KEY='你的 key'

# 1. 建库（需要 kb_corpus/，见上节；已建好则复用）
python loader.py --config configs/v2_tier1.json

# 2. 评测：60 题，输出 hit@10 / hit@3 / MRR / 分段延迟
python eval/run_eval.py --config configs/v2_tier1.json --tag baseline

# BM25 只做本地稀疏召回；hybrid 将向量和 BM25 的排名用 RRF 融合
python eval/run_eval.py --config configs/v2_tier1.json --no-rewrite \
    --no-rerank --retrieval-mode bm25 --tag bm25
python eval/run_eval.py --config configs/v2_tier1.json --no-rewrite \
    --retrieval-mode hybrid --tag hybrid

# 3. 起服务
python -m uvicorn api:app --port 8000
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
     -d '{"question":"Flink 的 Watermark 解决什么问题？"}'
```

**离线自检（不花一分钱额度，43 项断言）：**

```bash
python tests/test_p0_offline.py      # 25 项：切分元信息、语料指纹、索引复用与重建
python tests/test_p1_retriever.py    # 13 项：重复文本映射、无兜底、短路可见
python tests/test_bm25_offline.py    # 4 项：BM25 无 embedding、中文 token、RRF
python tests/test_official_corpus.py # catalog、MDX 清洗、manifest（mock 下载）
```

---

## 评测怎么做的（可复核，不靠人眼挑）

评测集每条给三个字段，由脚本机械解析成 gold：

```json
{"question": "mapred-site.xml 里怎么让 MapReduce 跑在 YARN 上？",
 "section":  "关键配置文件清单",
 "anchors":  ["mapreduce.framework.name"],
 "source":   "L01-04"}
```

`eval/resolve_gold.py` 判定规则：**章节命中 ∧ 全部锚点命中**。
人复核的是"这一章 + 这几个词是不是答案所在"，而不是在 531 块里挑出一块。
当前 **60 题（20 术语 / 20 跨文档 / 20 口语化）全部锁定**，0 条需要人工兜底。

跨文档题写成两个目标，这样"只找到一半证据"才可测量：

```json
"targets": [
  {"section": "消费起始位置",            "anchors": ["起始"],       "source": "L37"},
  {"section": "四、Offset 提交策略对照表", "anchors": ["commitSync"], "source": "L21"}
]
```

除了 `hit@k`/`MRR`，还报一个更严的指标：**跨文档全目标覆盖**
—— 17 道跨文档题里，两个证据都进 top-3 的比例。原默认向量配置只有 **0.235**。

指标：`hit@10`（召回候选前 10）、`hit@topn`（流水线最终结果）、`MRR@topn`，延迟分段计时。

**带 LLM 的配置单次数字不可信** —— 同一配置重跑三次得到 `0.80 / 0.85 / 0.85`。
所有结论都按多次取样给区间。

---

## 实验记录

**60 题（20 术语 / 20 跨文档 / 20 口语化），531 块索引：**

| 配置 | n | hit@10 | 最终 hit@3 | MRR@3 | P50(s) | P95(s) | 跨文档全目标 |
|---|---:|---:|---:|---:|---:|---:|---:|
| rewrite off + rerank on（运行 1） | 60 | 0.833 | 0.667 | 0.589 | 0.767 | 0.915 | 0.235 |
| rewrite off + rerank on（运行 2） | 60 | 0.833 | 0.650 | 0.583 | 0.724 | 0.829 | 0.235 |
| rewrite on（plain） + rerank on | 60 | 0.817 | 0.633 | 0.564 | 1.422 | 2.568 | 0.118 |
| rewrite off + rerank off | 60 | 0.833 | 0.600 | 0.433 | 0.307 | 0.409 | 0.118 |

表中“最终 hit@3”对应评测脚本的 `hit@topn`（`top_n=3`）。`rewrite off + rerank on`
另有第三次重跑：hit@10=0.833、hit@3=0.667、MRR=0.589、P50=0.724s、P95=0.859s；
因此表格保留两次代表性运行，不把 LLM/网络抖动抹平。历史 `summary.csv` 行里的
`rewrite` 字段曾把 `--rewrite-mode off` 记成 1，配置状态以 tag 和运行命令为准。

**BM25 / hybrid 实跑（同一 60 题，2026-11-13）：**

| 配置 | recall_k | top_n | hit@10 | 最终 hit@topn | MRR@topn | P50(s) | P95(s) | 跨文档全目标覆盖 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hybrid，rewrite off + rerank on | 10 | 3 | 0.850 | 0.717 | 0.622 | 0.735 | 0.844 | 0.353 |
| hybrid，rewrite off + rerank on | 50 | 8 | 0.850 | 0.933 | 0.715 | 1.420 | 1.551 | 0.706 |

明细保存在 `eval/results/hybrid_r10_t3.csv` 和 `eval/results/hybrid_r50_t8.csv`（目录被 gitignore，
只作为本机跑批证据）；汇总行已并入受版本管理的 `eval/results/summary.csv`（tag 为
`hybrid_r10_t3` / `hybrid_r50_t8`，hit/MRR 由上述两份明细逐题复算，P50/P95 取自该轮控制台输出）。`r10/t3` 相对原默认配置的跨文档覆盖从 `0.235` 提到 `0.353`；
放大到 `r50/t8` 后覆盖为 `0.706`，与向量-only 的同口径结果持平，说明这时主要杠杆仍是候选池、最终条数与 rerank。

**官方混合语料首轮实跑（2026-11-17）：**

官方快照为 17 篇 / 641,171 字符；与 31 篇个人笔记合并后为 48 文件 / 809,137 字符 / 2,311 块，
使用当时的 `official_mix.json`（现已删除，与 `v2_tier1.json` 同语料）。在原 60 题
（gold 仍主要指向个人笔记）上：

| 配置 | hit@10 | 最终 hit@3 | MRR@3 | 跨文档全目标覆盖 | P50(s) |
|---|---:|---:|---:|---:|---:|
| official mix + BM25 | 0.633 | 0.467 | 0.375 | 0.059 | 0.001 |
| official mix + 向量 + rerank | 0.633 | 0.517 | 0.458 | 0.176 | 0.809 |
| official mix + hybrid + rerank | 0.667 | 0.567 | 0.483 | 0.235 | 0.811 |

结果文件为 `eval/results/official_mix_bm25_v2.csv`、`official_mix_hybrid_v2.csv` 与
`eval/results/mixed_r10_t3.csv`（tag `mixed_r10_t3`）。
同一语料上向量 → hybrid 提升 hit@3 `0.517→0.567`、覆盖 `0.176→0.235`。
但这只是"gold 仍在中文笔记里"的情形；把金标换到官方英文文档上，结论反过来了，见下一节。

**混合语料参数扫描（60 题，2026-11-22，gold 仍按个人笔记标注）**

| 配置 | recall_k | top_n | hit@10 | 最终 hit@n | MRR | 跨文档全目标覆盖 | P50(s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 向量 + rerank | 10 | 3 | 0.633 | 0.517 | 0.458 | 0.235 | 0.624 |
| 向量 + rerank | 20 | 5 | 0.633 | 0.717 | 0.559 | 0.235 | 0.758 |
| 向量 + rerank | 50 | 8 | 0.633 | 0.733 | 0.556 | **0.353** | 1.229 |
| 向量 + rerank | 100 | 5 | 0.633 | 0.767 | 0.568 | 0.294 | 1.968 |
| hybrid + rerank | 10 | 3 | 0.667 | 0.567 | 0.483 | 0.235 | 0.648 |
| hybrid + rerank | 50 | 8 | **0.717** | **0.783** | **0.579** | 0.294 | 1.324 |

三条读数：① `hit@10` 在向量模式下恒为 `0.633`，说明池子放大只改善"排进去"，改不了"召不回来"；
② hybrid 把 `hit@10` 从 `0.633` 抬到 `0.717`，但跨文档覆盖最高的是**向量 r50/t8 的 0.353** ——
单点命中与"两处事实同时进前 8"不是同一件事，融合会让排名更均匀、也更容易把某一处挤下去；
③ `recall_k=100` 已无覆盖收益（0.294 < 0.353）却把 P50 推到 1.97 s，池子过 50 就白花。

**官方资料题集（24 题，2026-11-22，gold 全部落在官方文档）**

`eval/eval_set_official.json`：20 单目标 + 4 跨文档，标注方式与 60 题一致（section ∧ anchors ∧ source），
`resolve_gold.py` 机械化解析 **24/24 全 ok、0 题需人工**。这才是"换官方长文后检索能力如何"的度量：

| 配置 | recall_k | top_n | hit@10 | 最终 hit@n | MRR | 跨文档覆盖(4 题) |
|---|---:|---:|---:|---:|---:|---:|
| 向量 + rerank | 10 | 3 | **0.500** | 0.417 | 0.389 | 0.000 |
| hybrid + rerank | 10 | 3 | 0.375 | 0.333 | 0.312 | 0.000 |
| hybrid + rerank | 50 | 8 | 0.333 | **0.583** | **0.464** | 0.250 |

**hybrid 在这里反而比纯向量差**（`0.375 < 0.500`）。机制查过了，不是偶然：
官方文档是英文，题目是中文，`_tokenize` 产出的中文单字/二元组在官方语料里几乎不存在 ——
抽 8 道题统计，问题词在官方文档中的命中率平均只有 **7.8%**（最高 23%、最低 0%，
能命中的基本是 `watermark`、`kafka` 这类 ASCII 术语）。BM25 因此退化成噪声排序，
RRF 又把噪声排进前 10，把向量的正确结果顶掉。

结论要分两种语料写：
- **同语言（中文题 → 中文笔记）**：小候选池下 BM25 补硬词是稳定正收益；
- **跨语言（中文题 → 英文官方文档）**：BM25 无词可匹配，hybrid 是负收益，应当只用向量。

跨文档覆盖在官方题集上基本为 0（4 题里最多覆盖 1 题）。这不是 rerank 的问题：官方文档
单篇最长 136 K 字符（ZooKeeper admin 387 块），两个目标分散在两篇长文里，r10 池子装不下。
真要解决得先做跨语言检索（查询翻译或双语嵌入），不是调参能救的。

这不是"官方资料无效"的结论：gold/query 分布仍按个人笔记设计时，官方长文只是同主题干扰源；
换成本节这套官方题集后，才是真正的能力读数。两组数字不能互相替代。

按类别拆（rewrite off + rerank on）：

```
类别        n    hit@10   hit@3   MRR
term       20    0.900    0.800   0.742
colloquial 20    0.800    0.600   0.508
multi      20    0.800    0.550   0.500
```

**候选池 vs 最终条数（60 题，rewrite off，rerank on）**

```
recall_k  top_n   hit@k   MRR@k   跨文档全目标覆盖   p50(s)
10        3       0.667   0.589   0.235            0.72   ← 原默认
20        3       0.733   0.644   0.412            0.90
50        3       0.783   0.681   0.412            1.38
20        5       0.833   0.667   0.471            0.92
20        8       0.883   0.676   0.471            0.92
50        5       0.867   0.699   0.529            1.36
50        8       0.917   0.710   0.706            1.43   ← 当前最优
50        8（关掉 rerank）0.750  0.466  0.235     0.31
100       5       0.900   0.713   0.529            2.25
```

三条结论：

1. **两个参数要一起放大**。只放大候选池（r50/t3）覆盖 0.412；只放大最终条数（r20/t8）0.471；
   同时放大（r50/t8）才到 0.706。
2. **覆盖的分水岭在 rerank，不在候选池**。同样 r50/t8，关掉 rerank 只有 0.235——
   因为余弦排序会把第二处事实压到第 12–50 名，只取前 8 条永远只拿到第一处。
   精排的作用不是"排得更准"，而是**把分属不同文件的两个证据都顶进前 8**。
3. **候选池过了 50 就没收益**（r100/t5 仍 0.529），继续加只会让 rerank 变慢（2.25 s）。

**为什么 20 题的 0.95 不可信**：那套题 15/20 是术语型，而语料本身就是术语密集的技术笔记，
等于拿最有利的分布去测。扩到三类各 20 后，hit@10 掉到 0.833 —— **这才是这套语料的真实水平**。
20 题时代的所有结论方向仍然成立（改写仍是负收益、rerank 仍有收益），但幅度都得打折。

**早期 20 题的结果**（保留作对照，`*` 为 heading-aware 之前的 457 块索引）：

```
配置                          hit@10        hit@3   MRR     p50(s)
plain rewrite                0.80/0.85*    0.70*   0.675*  1.43*
protected rewrite            0.85/0.85*    0.70*   0.675*  1.52*
strict rewrite               0.85/0.90*    0.70*   0.675*  1.43*
rewrite off                  0.95/0.95*    0.80*   0.742*  0.82*
plain rewrite                0.95/0.95     0.80    0.775   1.44
rewrite off                  0.95/0.95     0.85    0.792   0.72
rewrite off + rerank off     0.95          0.75    0.575   0.33
```

全链路分段（531 块，5 题，中位）：

```
rewrite      0.703 s  13.2%
query_embed  0.307 s   5.7%
vector_scan  0.032 s   0.6%   ← 这一层不值得优化
rerank       0.480 s   9.0%
generate     3.584 s  67.1%   ← 唯一的大头
```

---

## 工程问题记录

三个**会让评测数字失真、但不影响使用者感受**的缺陷，都是先测出来才修的：

1. **用 `text` 当字典键回查 chunk**。531 块里有 2 组重复文本，后者覆盖前者，
   rerank 结果会静默映射到另一个 chunk。改为全程传下标。
2. **映射失败时 `return chunks[0]` 兜底**。这是最坏的失败模式 —— 错得完全正常。
   改为抛异常并带上返回内容前缀。
3. **`recall_k <= rerank_top_n` 时精排被静默跳过**。跑消融时 `rerank on/off` 两组
   会变成同一组却看不出来。现在发 `RuntimeWarning`，每块带 `rerank_applied`。
4. **切分只在空行处断开**。笔记里常见「上一节代码块没结束、下一节标题就顶上来」，
   于是标题落在块中间，整块向量被前一节污染 —— `动态表` 那块的 gold 排到第 49 名。
   改为**在标题行行首强制断开**（`heading_aware`）：同一条查询，该块从第 49 名升到第 5 名，
   整体 hit@3 `0.80 → 0.85`、MRR `0.742 → 0.792`。

---

## 已知限制

- **31 篇语料不足以断言泛化性**。所有结论只限定在**配置之间的相对差异**上，
  不宣称绝对召回水平。
- **跨文档题需要更大的候选池和最终条数**。同一批 17 道跨文档题，
  默认设置（recall_k=10 / top_n=3）只能找齐 23.5% 的两个证据；
  放宽到 **recall_k=50 / top_n=8** 后可到 **70.6%**，代价是 p50 从 0.72 s 涨到 1.43 s。
  瓶颈定位见下节——不是"没拆开问"，是候选池太小。
- 短小节会被合并进相邻块（119 / 531 块的 `sections` 里有多个标题）。
  如果 gold 只对应其中一个小节，块里的其余内容仍是噪声。
  彻底解法是允许更小的块，但那会让块向量信息量下降 —— 这条边界还没测。
- 生成阶段未接入，评测只覆盖检索链路。

---

## 这个项目是怎么来的

最初是课程作业的第二阶段收官练习：5 篇课程笔记 + 5 层架构 + 数答案关键词的"评测"。

2026-11 在保留分层骨架的前提下重做：

- 语料换成 31 篇个人工程笔记，冻结快照 + manifest 保证可复现
- 评测从"数答案里的关键词"换成 gold chunk 上的 `hit@k` / `MRR`
- 参数可注入，消融可脚本化
- 修掉上面三处会让数字失真的实现缺陷

顺带发现：旧版 README 的「返回示例」用的是「Kafka 的 LEO 和 HW 是什么」，
而语料快照里**没有任何 LEO / HW 的定义**（全库 0 处命中）——
那段示例答案（包括 `"snippet": "LEO 表示日志最后偏移..."`）只能是模型补的，不是检索出来的。
该示例已从本文档移除；`eval_set.json` 的 5 道题本身都可回答，没有这个问题。

---

## 下一步

```
1  rerank 批量化 / 缓存     r50/t8 下 rerank 占全链路 75%（1.07 s / 1.43 s），是新的瓶颈
2  BM25 + 混合检索（RRF）   剩余 3 个目标连 recall_k=50 都进不来（名次 54–164），属关键词型漏检
3  chunk_size 256 / 1000 消融
4  生成层（限长 / 流式）     占全链路 67%，评测尚未覆盖
```

**已试过并判定无效的**：查询分解。把复合问题拆成子问题各自召回再 RRF 融合，
跨文档全目标覆盖 **0.235 → 0.235（一点没动）**，hit@3 只涨 0.017，代价是 p50 从 0.72 s 到 1.99 s。
原因：漏掉的目标在向量空间里排 12–164 名，换一种问法也召不回来——问题不在"问法"。

---

## 目录结构

```
knowledge_base/
├─ config.py               ① 配置层（RAGConfig，可注入）
├─ loader.py               ② 数据层（切分 + 元信息 + 语料指纹）
├─ retriever.py            ③ 检索层（召回 + rerank）
├─ generator.py            ④ 生成层（4 种改写模式）
├─ api.py                  ⑤ 服务层（FastAPI）
├─ configs/                实验配置（v2_tier1.json）
├─ eval/                   评测集、gold 解析、跑批脚本、结果 CSV
├─ bench/                  分段耗时探针 + 基线落档
├─ tests/                  43 项离线断言（零 API 调用）
├─ tools/make_corpus.py    从个人笔记生成冻结语料快照
├─ kb_corpus.manifest.json 语料清单（路径 + sha256 + 字符数，无内容）
├─ configs/official_sources.json 版本固定的官方来源目录
├─ tools/make_official_corpus.py 官方资料冻结器（正文只落本机）
├─ evaluator_demo.py       旧版评测（只统计答案关键词覆盖，已被 eval/ 取代）
├─ official_corpus.manifest.json 官方快照清单（生成后出现，不含正文）
└─ kb_store/               向量库（自动生成，gitignore）
```
