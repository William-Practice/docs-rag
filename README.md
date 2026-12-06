# 个人笔记 RAG 检索系统

> 31 篇个人工程笔记 + 17 篇版本固定官方资料 / 809,137 字符 / 2,311 块（chunk 500）；实验口径切到 chunk 1000 后为 **1,264 块**（`configs/v2_tier1_c1000.json`，语料未变、`corpus_fp` 相同）
> 5 层架构，纯 HTTP 调模型，带可复现的检索评测与消融。

这不是一个"我搭了个 RAG"的 demo，而是一个**能证伪自己的检索实验平台**——下面每条结论都有对应的跑批脚本、落盘结果和重跑次数。

---

## 结论速览

60 题口径（20 术语 / 20 跨文档 / 20 口语化）。**注意语料分两代**：前 5 行为 531 块
（仅 31 篇个人笔记）口径；标注「2,311 块」的行是并入 17 篇官方文档后的口径。**两组不可横比。**

| 结论 | 数字 |
|---|---|
| 题量 20 → 60，指标大幅下降 | hit@10 `0.95 → 0.833`，hit@3 `0.85 → 0.667`，MRR `0.79 → 0.589` |
| Query 改写是负收益，且慢一倍（531 块口径） | hit@3 `0.667 → 0.633`，MRR `0.589 → 0.564`，耗时 `0.72 → 1.42 s` |
| Rerank 是真收益 | MRR `0.433 → 0.589`；跨文档全目标覆盖 `0.118 → 0.235`；代价 `+0.42 s` |
| 候选池与最终条数要一起放大 | 覆盖 `0.235 → 0.706`（r10/t3 → r50/t8），p50 `0.72 → 1.43 s` |
| 覆盖的分水岭在 rerank | 同 r50/t8 关掉 rerank 回落 `0.235`——余弦顺序把第二处事实压到第 12–50 名 |
| **2,311 块基线（r10/t3，rewrite off + rerank on）** | 召回@10 `0.800`、最终 hit@3 `0.650`、MRR `0.564`、跨文档覆盖 `0.235`（tag `mixed_rewrite_off_new`） |
| **改写的作用随语料翻转** | 531 块：`0.667 → 0.633`（负收益）；2,311 块：最终 hit@3 `0.650 → 0.783`、MRR `0.564 → 0.633`，但覆盖 `0.235 → 0.118`、p50 `0.61 → 1.23 s` → 提质但牺牲覆盖、代价翻倍，默认仍 `off` |
| **rerank 在 2,311 块上仍成立** | 关掉：最终 hit@3 `0.567`、MRR `0.417`、覆盖 `0.118`；打开：`0.650 / 0.564 / 0.235` |
| **BM25 混合只适合同语言** | 60 题（中文笔记）覆盖 `0.235 → 0.294`、最终 hit@3 `0.650 → 0.683`；官方文档题集（中文题→英文文档）`0.500 → 0.375`（−0.125，问题词命中率仅 7.8%） |
| 语料涨到 2,311 块后向量层成瓶颈 | 占比 `0.6% → 18.2%`；numpy 化后扫描 `0.147 → 0.005 s`，P50 −23%，指标逐位不变 |
| 生成是唯一大头 | 占全链路 `67.1%` |
| 端到端（c1000 / t10 / grounded / glm-4-air） | ctx 全中 `0.933`、锚点 `0.975`、答案技术词支持率 `0.994`、伪引用 `0`、答案中位 `529` 字、生成 p50 `2.92 s`、总 p50 `4.63 s` |

---

## 两条被数据推翻的判断

- **以为 `glm-4v-flash` 是选型错误**（当时只测过 `glm-4-flash`，35 字符/秒，是 `glm-4v-flash` 的 27%，结论是"选它没错"）：12-06 把 `glm-4-air` 放进来重测，60 题生成 p50 `14.77 → 2.84 s`，锚点覆盖与技术记号覆盖不降反升，**旧结论被推翻，默认模型已换成 air**（EXPERIMENTS §9.6）。
- **以为向量层该先优化**：531 块时只占 0.6%，做完最多省 4 ms，当时取消了；语料涨到 2,311 块后同一层升到 18.2%，于是回来做——行归一化矩阵 + mmap + 一次矩阵乘，扫描 `0.147 → 0.005 s`，P50 −23%，**指标逐位不变**。

> 优化的第一件事是确认瓶颈在哪，不是先把热门技术堆上去。

---

## 自查：旧版的示例答案不是检索出来的

旧版 README 的示例问的是「Kafka 的 LEO 和 HW 是什么」，而语料快照里**没有任何 LEO / HW 的定义**（全库 0 处命中）——那段示例答案只能是模型补的，不是检索出来的。

该示例由课程作业阶段直接贴入、没有回查语料，已在重构时删除。当前 `eval/eval_set_v2.json` 的题目均已锁定 gold，不存在这个问题。

---

## 环境要求

- Python 3.10+（代码使用了 `str | None`、`list[str]` 等 PEP 604/585 注解）
- 依赖：见 `requirements.txt`

## 快速开始

# Debian / Ubuntu：若 python 命令不存在，先装别名包
sudo apt install python-is-python3

pip install -r requirements.txt
export ZHIPU_API_KEY='你的 key'

# 定稿口径：chunk 1000 / hybrid / recall_k 50 / top_n 10 / rerank on / rewrite off
python loader.py --config configs/v2_tier1_c1000.json
python eval/run_eval.py --config configs/v2_tier1_c1000.json \
    --eval-set eval/eval_set_v2_c1000.json --recall-k 50 --top-n 10 --tag c1000_t10

# 端到端生成评测（--eval-set 必填，题集与切分必须配套）
python eval/run_gen.py --eval-set eval/eval_set_v2_c1000.json \
    --config configs/v2_tier1_c1000.json --top-n 10 --save-answers --tag gen
python -m uvicorn api:app --port 8000


**离线自检（不花一分钱额度，43 项断言）：**

```bash
python tests/test_p0_offline.py       # 25 项：切分元信息、语料指纹、索引复用与重建
python tests/test_p1_retriever.py     # 13 项：重复文本映射、无兜底、短路可见
python tests/test_bm25_offline.py     # 4 项：BM25 无 embedding、中文 token、RRF
python tests/test_official_corpus.py  # catalog、MDX 清洗、manifest（mock 下载）
```

---

## 已知限制

- **48 篇语料（31 篇个人笔记 + 17 篇官方文档）仍不足以断言泛化性**。所有结论只限定在**配置之间的相对差异**上，不宣称绝对召回水平。
- **跨语言是缺口**：中文题 → 英文官方文档，BM25 命中率仅 7.8%，hybrid 在这里是负收益（`0.375 < 0.500`）。同语言与跨语言要分开报，不合并。
- 生成侧只做了 grounded 端到端抽样（`eval/run_gen.py`，60 题、`glm-4-air`），覆盖引用与锚点，不覆盖开放式长答质量。

---

## 结构

`config.py` ①配置 → `loader.py` ②数据 → `retriever.py` ③检索 → `generator.py` ④生成 → `api.py` ⑤服务。

模型全部走智谱开放平台，纯 `urllib` + `json`，**不依赖 LangChain / Chroma**——能讲清 embedding 和 rerank 的原始协议，比会调包有用。

**完整实验记录、语料明细、逐题失败机制、工程缺陷复盘见 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)。**
