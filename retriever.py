"""
retriever.py — ③ 检索层：BM25 / 向量召回 → RRF（可选）→ Rerank 精排

P1 改造（2026-11-08）
① 全程用 **chunk 下标** 传递，不再拿 text 当字典键
   实测：457 块里有 2 组重复文本（4 块）。用 text 回查时后者覆盖前者，
   rerank 结果会静默映射到另一个 chunk，评测数字随之失真。
② 去掉 `chunks[0]` 兜底。映射不上就抛异常 —— 静默返回第一段是最坏的失败模式，
   因为它看起来完全正常。
③ 结果带 `rerank_applied`。recall_k <= rerank_top_n 时精排会短路，
   这时若还当作"已 rerank"去跑消融，测出来的其实是 rerank off。
"""

import json
import math
import os
import re
import urllib.request
import warnings
from collections import Counter, defaultdict

from config import *                      # RERANK_URL / LLM_API_KEY / 旧常量名
from config import DEFAULT_CONFIG, RAGConfig
from embedding_utils import embed, cosine_similarity

try:                                     # numpy 只是加速层：缺失时退回纯 Python 循环
    import numpy as _np
except ImportError:                      # pragma: no cover
    _np = None


# 不引入 jieba 等运行时依赖：ASCII 技术标识符按整体匹配，中文同时保留
# 单字和相邻二元组。这样 "mapred-site.xml"、"--to-earliest"、"动态表"
# 这类 BM25 擅长的硬词都不会被向量模型的近义改写掩盖。
_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:@+-]+|[\u4e00-\u9fff]+")


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for part in _TOKEN_RE.findall(text or ""):
        if part[0] >= "\u4e00" and part[0] <= "\u9fff":
            chars = list(part)
            tokens.extend(chars)
            tokens.extend("".join(chars[i:i + 2]) for i in range(len(chars) - 1))
        else:
            token = part.lower()
            tokens.append(token)
            # Markdown 表格里常把文件名写成绝对路径；问题通常只写 basename。
            # 同时保留完整 token，避免损失精确路径查询能力。
            if "/" in token:
                tokens.extend(piece for piece in token.split("/") if len(piece) > 1)
            # 配置键通常是 dotted identifier（mapreduce.framework.name），而问题
            # 常只提其中的实体名；保留完整键并补组件，IDF 会压低通用组件的权重。
            if any(sep in token for sep in (".", ":", "@")):
                tokens.extend(piece for piece in re.split(r"[.:@]+", token) if len(piece) > 1)
    return tokens


class _BM25Index:
    """内存 BM25 索引；索引从 kb 的文本懒构建，不写入持久化 JSON。"""

    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.tf: list[Counter[str]] = []
        self.postings: dict[str, list[int]] = defaultdict(list)
        lengths = []
        for i, chunk in enumerate(chunks):
            counts = Counter(_tokenize(chunk.get("text", "")))
            self.tf.append(counts)
            lengths.append(sum(counts.values()))
            for term in counts:
                self.postings[term].append(i)
        self.lengths = lengths
        self.avgdl = (sum(lengths) / len(lengths)) if lengths else 0.0
        self.doc_count = len(chunks)

        # Robertson/Sparck Jones IDF；log1p 使高频词仍有非负但很小的权重。
        self.idf = {
            term: math.log1p((self.doc_count - len(docs) + 0.5) / (len(docs) + 0.5))
            for term, docs in self.postings.items()
        }

    def rank(self, query: str, top_n: int) -> list[tuple[int, float]]:
        if not self.doc_count or top_n <= 0:
            return []
        q_terms = set(_tokenize(query))
        scores: dict[int, float] = defaultdict(float)
        for term in q_terms:
            docs = self.postings.get(term)
            if not docs:
                continue
            idf = self.idf[term]
            for i in docs:
                tf = self.tf[i][term]
                norm = 1.0 - self.b + self.b * self.lengths[i] / (self.avgdl or 1.0)
                scores[i] += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)

        # 没命中任何词的文档保持 0 分，但加入排序尾部，保证返回条数契约不变。
        ranked = sorted(((i, scores.get(i, 0.0)) for i in range(self.doc_count)),
                        key=lambda x: (-x[1], x[0]))
        return ranked[:min(top_n, self.doc_count)]


_BM25_CACHE: dict[int, tuple[list[dict], _BM25Index]] = {}


def _bm25_index(kb: dict) -> _BM25Index:
    chunks = kb.get("chunks", [])
    key = id(chunks)
    cached = _BM25_CACHE.get(key)
    if cached is None or cached[0] is not chunks:
        # 用模块缓存而不是把对象塞回 kb，保证调用方仍可直接 json.dump(kb)。
        cached = (chunks, _BM25Index(chunks))
        _BM25_CACHE[key] = cached
    return cached[1]


_MAT_CACHE: dict[int, tuple[dict, "_np.ndarray"]] = {}


def _matrix_path(kb: dict) -> str | None:
    """向量矩阵缓存文件；索引里没写就按 kb_name 约定推导。"""
    meta = kb.get("meta") or {}
    cfg = meta.get("config") or {}
    persist_dir, kb_name = cfg.get("persist_dir"), cfg.get("kb_name")
    if not persist_dir or not kb_name:
        return None
    return os.path.join(persist_dir, meta.get("vector_matrix") or f"{kb_name}.vec.npy")


def _vector_matrix(kb: dict | None, chunks: list[dict]):
    """行归一化后的 (n_chunks, dim) 矩阵。取不到就返回 None，调用方退回纯 Python。"""
    if _np is None or kb is None or not chunks or "vec" not in chunks[0]:
        return None
    hit = _MAT_CACHE.get(id(kb))
    if hit is not None and hit[0] is kb and hit[1].shape[0] == len(chunks):
        return hit[1]

    dim = len(chunks[0]["vec"])
    path = _matrix_path(kb)
    mat = None
    if path and os.path.exists(path):
        try:
            loaded = _np.load(path, mmap_mode="r")
            if loaded.shape == (len(chunks), dim):
                mat = _np.asarray(loaded, dtype=_np.float32)
        except (OSError, ValueError):
            mat = None
    if mat is None:
        mat = _np.asarray([c["vec"] for c in chunks], dtype=_np.float32)
        norms = _np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mat = mat / norms
        if path:
            try:
                _np.save(path, mat)
            except OSError:
                pass

    if len(_MAT_CACHE) > 4:              # 只留最近几个库，避免评测脚本反复换配置时涨内存
        _MAT_CACHE.clear()
    _MAT_CACHE[id(kb)] = (kb, mat)
    return mat


def _vector_rank(query: str, chunks: list[dict], q_vec: list[float] | None = None,
                 top_n: int | None = None, kb: dict | None = None) -> list[tuple[int, float]]:
    q_vec = embed(query) if q_vec is None else q_vec
    mat = _vector_matrix(kb, chunks)
    if mat is not None:
        q = _np.asarray(q_vec, dtype=_np.float32)
        qn = float(_np.linalg.norm(q)) or 1.0
        # cosine_similarity 把 [-1,1] 线性映射到 [0,1]，这里保持同一量纲，分数可比
        scores = (mat @ (q / qn) + 1.0) / 2.0
        n = len(scores)
        k = n if top_n is None else min(top_n, n)
        if k < n:
            cand = _np.argpartition(-scores, k - 1)[:k]
        else:
            cand = _np.arange(n)
        # 与原实现同序：分数降序，同分按下标升序
        order = cand[_np.lexsort((cand, -scores[cand]))]
        return [(int(i), float(scores[i])) for i in order]
    scored = [(i, cosine_similarity(q_vec, c["vec"])) for i, c in enumerate(chunks)]
    scored.sort(key=lambda x: (-x[1], x[0]))
    return scored[:min(top_n, len(scored))] if top_n is not None else scored


def _rank_indices(query: str, chunks: list[dict], mode: str = "vector",
                  top_n: int | None = None, kb: dict | None = None,
                  q_vec: list[float] | None = None, rrf_k: int = 60,
                  rescue_k: int = 0) -> list[tuple[int, float]]:
    """返回 (chunk 下标, 召回分)，供 search 和离线评测共用。"""
    if mode == "vector":
        return _vector_rank(query, chunks, q_vec=q_vec, top_n=top_n, kb=kb)
    if mode == "bm25":
        if kb is None:
            kb = {"chunks": chunks}
        return _bm25_index(kb).rank(query, top_n or len(chunks))
    if mode != "hybrid":
        raise ValueError(f"未知 retrieval_mode={mode!r}，可用 vector/bm25/hybrid")

    limit = min(top_n or len(chunks), len(chunks))
    depth = max(limit, rescue_k)
    vector = _vector_rank(query, chunks, q_vec=q_vec, top_n=depth, kb=kb)
    if kb is None:
        kb = {"chunks": chunks}
    sparse = _bm25_index(kb).rank(query, depth)
    agg: dict[int, float] = defaultdict(float)
    for rank, (i, _) in enumerate(vector, 1):
        agg[i] += 1.0 / (rrf_k + rank)
    for rank, (i, _) in enumerate(sparse, 1):
        agg[i] += 1.0 / (rrf_k + rank)
    ordered = sorted(agg.items(), key=lambda x: (-x[1], x[0]))

    # 单路头部直达：RRF 里第 1 名只值 1/(60+1)，敌不过"两路都在 20 名"的块。
    #
    # 关键：把它**追加**在 RRF 前 limit 名之后，而不是抢占前面的位置。
    # 抢占会改写 recall_rank，而 eval 的 hit@10 是拿 recall 前 10 算的 ——
    # 那样 hit@10 数字就变成"混了一堆 BM25 头部"的另一种排序，跟历史不可比。
    # 追加则保持 RRF 前 limit 名原样，命中不了的块只是多进了候选池给 rerank 看。
    if not rescue_k:
        return ordered[:limit]
    base = ordered[:limit]
    base_ids = {i for i, _ in base}
    head = list(dict.fromkeys([i for i, _ in sparse[:rescue_k]] +
                              [i for i, _ in vector[:rescue_k]]))
    extra = [(i, agg.get(i, 0.0)) for i in head if i not in base_ids]
    return base + extra


def recall(query: str, kb: dict, recall_k: int | None = None,
          cfg: RAGConfig = DEFAULT_CONFIG, retrieval_mode: str | None = None,
          q_vec: list[float] | None = None) -> list[dict]:
    """只做候选召回，不调用 rerank；返回带 recall_rank 的 chunk。"""
    recall_k = cfg.recall_k if recall_k is None else recall_k
    chunks = kb.get("chunks", [])
    if not chunks or recall_k <= 0:
        return []
    mode = retrieval_mode or cfg.retrieval_mode
    scored = _rank_indices(query, chunks, mode=mode, top_n=recall_k,
                           kb=kb, q_vec=q_vec, rescue_k=cfg.rescue_k)
    recalled = []
    for rank, (i, score) in enumerate(scored, 1):
        ch = dict(chunks[i])
        ch["score"] = round(score, 6 if mode == "hybrid" else 4)
        ch["recall_rank"] = rank
        ch["_idx"] = i
        recalled.append(ch)
    return recalled


def _call_rerank_api(query: str, documents: list[str], top_n: int,
                     cfg: RAGConfig) -> list[dict]:
    """调智谱 rerank，归一成 [{"index": int|None, "score": float, "document": str|None}]"""
    body = json.dumps({
        "model": cfg.rerank_model,
        "query": query,
        "documents": documents,
        "top_n": top_n,
    }).encode("utf-8")

    req = urllib.request.Request(
        RERANK_URL, data=body,
        headers={
            "Authorization": f"Bearer {LLM_API_KEY}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    results = data.get("results") or data.get("data") or []
    if not results:
        raise RuntimeError(f"rerank 返回空结果：{str(data)[:200]}")

    out = []
    for r in results:
        score = r.get("relevance_score", r.get("score"))
        if score is None:
            raise RuntimeError(f"rerank 结果缺少分数字段：{str(r)[:200]}")
        out.append({
            "index": r.get("index"),
            "score": float(score),
            "document": r.get("document"),
        })
    return out


def _rerank(query: str, chunks: list[dict], top_n: int | None = None,
            cfg: RAGConfig = DEFAULT_CONFIG) -> list[dict]:
    """按 query 相关性精排。返回的每块都带 rerank_applied（True/False）。"""
    top_n = cfg.rerank_top_n if top_n is None else top_n
    if not chunks:
        return []

    # 候选本来就少于目标条数 → 无需精排。但必须让调用方知道"这次没精排"
    if len(chunks) <= top_n:
        return [{**c, "rerank_applied": False} for c in chunks]

    # 带上下文时给每块补一行 "来源 § 章节"：切分只保 500 字，
    # 精排看不到"这段出自哪一篇哪一节"，跨文档题里就分不清同名的技术名词。
    def _passage(c: dict) -> str:
        if not cfg.rerank_context:
            return c["text"]
        head = " ".join(x for x in ((c.get("source") or ""),
                                    ("§ " + c["section"]) if c.get("section") else "") if x)
        return f"{head}\n{c['text']}" if head else c["text"]

    passages = [_passage(c) for c in chunks]
    raw = _call_rerank_api(query, passages, top_n, cfg)

    # 同一内容可能出现多次：按出现顺序逐个消费，避免两个结果映射到同一块。
    # 键用「空白归一化」后的文本 —— 实测 rerank-pro 只返回 document 不返回 index，
    # 且 CRLF / 多余空格可能被服务端改写，严格相等会误判为"找不到"。
    def _key(t: str) -> str:
        return re.sub(r"\s+", " ", t).strip()

    by_text: dict[str, list[int]] = {}
    for i, text in enumerate(passages):
        by_text.setdefault(_key(text), []).append(i)

    out, seen = [], set()
    for item in raw:
        if item["index"] is not None:
            i = int(item["index"])
            if not 0 <= i < len(chunks):
                raise RuntimeError(
                    f"rerank 返回越界下标 {i}（候选共 {len(chunks)} 条）")
        else:
            doc = item["document"] or ""
            bucket = by_text.get(_key(doc))
            if not bucket:
                raise RuntimeError(
                    "rerank 返回的 document 在候选中找不到（无法映射到 chunk）；"
                    f"首 40 字={doc[:40]!r}")
            i = bucket.pop(0)

        if i in seen:
            continue
        seen.add(i)
        ch = dict(chunks[i])
        ch["rerank_score"] = round(item["score"], 4)
        ch["rerank_applied"] = True
        ch["_idx"] = i
        out.append(ch)

    if not out:
        raise RuntimeError("rerank 结果全部无法映射到候选 chunk")

    # 按 API 返回顺序（rerank-pro 自己按分数降序）；它可能忽略 top_n 返回全部，这里截断
    return out[:top_n]


def diversify(cands: list[dict], top_n: int, max_per_source: int = 0) -> list[dict]:
    """按来源做配额：同一篇最多占 max_per_source 条，超出的顺延给后位。

    跨文档题失败的常见形态不是"召不回"，而是 top_n 被同一篇文档占满，
    第二个目标所在的另一篇根本没机会出现。0 表示不限制（历史行为）。
    """
    if not max_per_source or max_per_source <= 0:
        return cands[:top_n]
    kept, overflow, used = [], [], {}
    for c in cands:
        src = c.get("source") or ""
        if used.get(src, 0) < max_per_source:
            used[src] = used.get(src, 0) + 1
            kept.append(c)
        else:
            overflow.append(c)
        if len(kept) >= top_n:
            break
    if len(kept) < top_n:
        kept.extend(overflow[:top_n - len(kept)])
    return kept[:top_n]


def search(query: str, kb: dict, recall_k: int | None = None,
           rerank_top_n: int | None = None,
           cfg: RAGConfig = DEFAULT_CONFIG,
           retrieval_mode: str | None = None) -> list[dict]:
    """
    检索主流程：按 cfg.retrieval_mode 召回 TopK → Rerank 精排 TopN

    :param kb: build_index() 返回的 {"chunks": [...]}
    :return: [{chunk_id, source, section, offset, text, score(召回分),
               recall_rank, rerank_score?, rerank_applied}]
    """
    recall_k = cfg.recall_k if recall_k is None else recall_k
    rerank_top_n = cfg.rerank_top_n if rerank_top_n is None else rerank_top_n
    chunks = kb.get("chunks", [])
    if not chunks:
        return []

    if recall_k <= rerank_top_n:
        warnings.warn(
            f"recall_k({recall_k}) <= rerank_top_n({rerank_top_n})：精排会短路，"
            "结果等同于 rerank off。跑消融时这会让 on/off 两组变成同一组。",
            RuntimeWarning, stacklevel=2)

    # ① 召回：vector / bm25 / hybrid。统一按下标传递，避免重复文本覆盖。
    recalled = recall(query, kb, recall_k=recall_k, cfg=cfg,
                      retrieval_mode=retrieval_mode)

    # ② Rerank 精排（配额开启时多取一些，才有多样化余地）
    depth = rerank_top_n * 3 if cfg.max_per_source else rerank_top_n
    ranked = _rerank(query, recalled, top_n=min(depth, len(recalled)), cfg=cfg)

    # ②' 分数截断：精排分差距过大的块直接丢，避免把别的话题塞进 prompt。
    # 阈值取相对值而非绝对值 —— rerank-pro 的分数尺度不稳定，相对比例才跨题可用。
    ratio = getattr(cfg, "min_score_ratio", 0.0) or 0.0
    if ratio > 0 and ranked:
        top = ranked[0].get("rerank_score")
        if top:
            ranked = [c for c in ranked
                      if (c.get("rerank_score") or 0.0) >= top * ratio]

    return diversify(ranked, rerank_top_n, cfg.max_per_source)


def recall_multi(sub_queries: list[str], kb: dict, recall_k: int | None = None,
                 rrf_k: int = 60, cfg: RAGConfig = DEFAULT_CONFIG) -> list[dict]:
    """多子查询召回 + RRF 融合，返回**精排前**的候选列表（供评测计算 hit@k）"""
    recall_k = cfg.recall_k if recall_k is None else recall_k
    chunks = kb.get("chunks", [])
    if not chunks:
        return []

    lists: list[list[int]] = []
    score_by_idx: dict[int, float] = {}
    for sub in sub_queries:
        scored = _rank_indices(sub, chunks, mode=cfg.retrieval_mode,
                               top_n=recall_k, kb=kb, rescue_k=cfg.rescue_k)
        lists.append([i for i, _ in scored])
        score_by_idx.update(dict(scored))

    if len(lists) == 1:
        return [dict(chunks[i], score=round(score_by_idx[i], 6), recall_rank=r, _idx=i)
                for r, i in enumerate(lists[0], 1)]

    agg: dict[int, float] = {}
    for lst in lists:
        for rank, idx in enumerate(lst, 1):
            agg[idx] = agg.get(idx, 0.0) + 1.0 / (rrf_k + rank)
    merged = sorted(agg.items(), key=lambda kv: -kv[1])[:recall_k]
    return [dict(chunks[i], score=round(s, 6), recall_rank=r, _idx=i)
            for r, (i, s) in enumerate(merged, 1)]


def search_multi(query: str, kb: dict, sub_queries: list[str] | None = None,
                 recall_k: int | None = None, rerank_top_n: int | None = None,
                 rrf_k: int = 60, cfg: RAGConfig = DEFAULT_CONFIG) -> list[dict]:
    """
    多子查询检索：每个子问题独立召回，用 RRF 融合，再用**原问题**精排。

    为什么用 RRF 而不是加权分数：不同子问题的余弦分数量纲不可比，
    但名次可比。RRF 只用名次，不需要调权重。

    子问题只有 1 个时，行为与 search() 一致（便于 A/B 对照）。
    """
    recall_k = cfg.recall_k if recall_k is None else recall_k
    top_n = cfg.rerank_top_n if rerank_top_n is None else rerank_top_n
    chunks = kb.get("chunks", [])
    if not chunks:
        return []

    recalled = recall_multi(sub_queries or [query], kb, recall_k=recall_k, rrf_k=rrf_k, cfg=cfg)
    return _rerank(query, recalled, top_n=top_n, cfg=cfg)


if __name__ == "__main__":
    from loader import build_index
    kb = build_index()
    q = "Kafka 的分区副本是怎么工作的？"
    print(f"\n查询: {q}\n")
    for i, c in enumerate(search(q, kb), 1):
        print(f"  #{i} recall={c['score']} rerank={c.get('rerank_score')} "
              f"applied={c.get('rerank_applied')} "
              f"[{c['source']} §{c.get('section','?')[:18]} #{c['chunk_id']}]")
        print(f"     {c['text'][:80].replace(chr(10), ' ')}")
