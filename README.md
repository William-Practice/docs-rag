# 个人笔记 RAG 检索系统

> 31 篇个人工程笔记 + 17 篇版本固定官方资料 / 809,137 字符 / 2,311 块（个人笔记单独口径 531 块）
> 5 层架构，纯 HTTP 调模型，带可复现的检索评测与消融。

这不是一个"我搭了个 RAG"的 demo，而是一个**能证伪自己的检索实验平台**——下面每条结论都有对应的跑批脚本、落盘结果和重跑次数。

---

## 结论速览

60 题口径（20 术语 / 20 跨文档 / 20 口语化）。

| 结论 | 数字 |
|---|---|
| 题量 20 → 60，指标大幅下降 | hit@10 `0.95 → 0.833`，hit@3 `0.85 → 0.667`，MRR `0.79 → 0.589` |
| Query 改写是负收益，且慢一倍 | hit@3 `0.667 → 0.633`，MRR `0.589 → 0.564`，耗时 `0.72 → 1.42 s` |
| Rerank 是真收益 | MRR `0.433 → 0.589`；跨文档全目标覆盖 `0.118 → 0.235`；代价 `+0.42 s` |
| 候选池与最终条数要一起放大 | 覆盖 `0.235 → 0.706`（r10/t3 → r50/t8），p50 `0.72 → 1.43 s` |
| 覆盖的分水岭在 rerank | 同 r50/t8 关掉 rerank 回落 `0.235`——余弦顺序把第二处事实压到第 12–50 名 |
| 语料涨到 2,311 块后向量层成瓶颈 | 占比 `0.6% → 18.2%`；numpy 化后 P50 `0.809 → 0.624 s`（−23%），指标逐位不变 |
| 生成是唯一大头 | 占全链路 `67.1%` |

---

## 两条被数据推翻的判断

- **以为 `glm-4v-flash` 是选型错误**：实测 `glm-4-flash` 只有 35 字符/秒，是 `glm-4v-flash`（128 字符/秒）的 27%——**选它是对的，只是原代码没写清理由**。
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

python loader.py --config configs/v2_tier1.json
python eval/run_eval.py --config configs/v2_tier1.json --tag baseline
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

- **31 篇语料不足以断言泛化性**。所有结论只限定在**配置之间的相对差异**上，不宣称绝对召回水平。
- **跨语言是缺口**：中文题 → 英文官方文档，BM25 命中率仅 7.8%，hybrid 在这里是负收益（`0.375 < 0.500`）。同语言与跨语言要分开报，不合并。
- 生成阶段未接入评测，当前只覆盖检索链路。

---

## 结构

`config.py` ①配置 → `loader.py` ②数据 → `retriever.py` ③检索 → `generator.py` ④生成 → `api.py` ⑤服务。

模型全部走智谱开放平台，纯 `urllib` + `json`，**不依赖 LangChain / Chroma**——能讲清 embedding 和 rerank 的原始协议，比会调包有用。

**完整实验记录、语料明细、逐题失败机制、工程缺陷复盘见 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)。**
