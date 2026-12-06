"""
generator.py — ④ 生成层：Query 重写 + 拼 Prompt + GLM 生成（答案 + 来源）
纯 HTTP/JSON 调用 GLM
"""

import json
import re
import urllib.request
import warnings

from config import *                      # LLM_BASE_URL / LLM_API_KEY
from config import DEFAULT_CONFIG, RAGConfig
from retriever import search

# 改写时必须原样保留的"技术记号"：英文单词 / 文件名 / 配置键 / 命令行参数。
# 中文问题里出现的 ASCII token 几乎都是实体（Kafka、ISR、mapred-site.xml、--to-earliest），
# 而实测 plain rewrite 恰恰会动它们：mapred-site.xml → mapreduce-site.xml。
_PROTECTED = re.compile(r"[A-Za-z][A-Za-z0-9_.\-]{1,}")


def protected_terms(question: str) -> list[str]:
    return sorted({m.group(0) for m in _PROTECTED.finditer(question)})


def missing_terms(question: str, rewritten: str) -> list[str]:
    """改写后没能保留下来的受保护词（大小写不敏感）"""
    low = rewritten.lower()
    return [t for t in protected_terms(question) if t.lower() not in low]


def _glm_chat(prompt: str, temperature: float | None = None, model: str | None = None,
              cfg: RAGConfig = DEFAULT_CONFIG, max_tokens: int | None = None) -> str:
    temperature = cfg.temperature if temperature is None else temperature
    model = cfg.llm_model if model is None else model
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }
    # 只给 answer() 用：实测 Q58/Q59 都在 ~2000 字处被 API 硬截断（列到第 33 条），
    # 说明"长度靠 prompt 请求"没用，必须在协议层截。
    if max_tokens:
        payload["max_tokens"] = max_tokens
    body = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        f"{LLM_BASE_URL}chat/completions", data=body,
        headers={
            "Authorization": f"Bearer {LLM_API_KEY}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def rewrite_query(question: str, cfg: RAGConfig = DEFAULT_CONFIG,
                  mode: str | None = None) -> str:
    """
    把口语问题改写成书面问题。四种模式（实测结论见 AGENTS.md §8.2）：

      off       直接返回原问题（不调 LLM，结果确定）
      plain     原实现：纯 LLM 改写。**实测是负收益**——会改坏文件名和实体
      protected 改写 + 把丢失的受保护词补回查询末尾
      strict    改写结果只要丢了任一受保护词，就整体作废退回原问题
    """
    mode = (mode or getattr(cfg, "rewrite_mode", "plain")).lower()
    if mode == "off":
        return question

    terms = protected_terms(question)
    # 只有 protected / strict 才加守卫。plain 保持原实现（无守卫），
    # 否则它也会被顺带修好，历史数字就不可比了 —— 实测正是如此。
    guard = ""
    if mode in ("protected", "strict") and terms:
        guard = "\n必须原样保留下列术语，不许翻译、改写、纠错、补全：" + "、".join(terms)
    prompt = f"""把下面口语问题改写成适合文档检索的清晰问题。
要求：补全代词、改书面语、保留原意，只输出改写后的问题，不要其他内容。{guard}

问题：{question}
改写："""
    out = _glm_chat(prompt, temperature=0.1, cfg=cfg)

    if mode == "plain":
        return out

    lost = missing_terms(question, out)
    if mode == "protected":
        return out if not lost else f"{out} {' '.join(lost)}"

    if mode == "strict":
        if lost:
            warnings.warn(f"改写丢失受保护词 {lost}，退回原问题", RuntimeWarning, stacklevel=2)
            return question
        return out

    raise ValueError(f"未知 rewrite_mode: {mode}（可选 off/plain/protected/strict）")


_DECOMP_PROMPT = """把下面这个问题拆成可以独立检索的子问题，最多 {n} 个。

规则：
1. **只在问题确实包含两个及以上独立信息需求时才拆。** 只问一件事就原样输出一行，
   不要为了凑数量而拆。
2. 每个子问题必须**脱离上下文也能读懂**：不得出现"它/这个/该/上面"这类代词，
   需要指代时把原词补全（例：把"它和 Rebalance 什么关系"写成"Kafka 的 Lag 和 Rebalance 什么关系"）。
3. 子问题之间不得互相重复，也不要输出"分别是什么"这类要再拆一次的问题。
4. 必须原样保留技术名词、文件名、配置项、命令（不得翻译、不得改写、不得补全）。
5. 每行一个子问题，不要编号、不要解释、不要额外文字。

问题：{q}
子问题："""


def decompose_query(question: str, cfg: RAGConfig = DEFAULT_CONFIG,
                    max_sub: int = 2) -> list[str]:
    """
    把复合问题拆成可独立检索的子问题。

    为什么要拆：一个 chunk 装不下两处事实，单轮检索对跨文档题几乎必然漏一半
    （实测 60 题里跨文档全目标覆盖只有 0.235）。

    安全网：
      · 受保护词（文件名/命令/参数名）必须在输出里出现，否则退回原问题
      · 输出超过 max_sub 行只取前 max_sub
      · 任何异常一律退回 [question] —— 分解失败不能比不分解更差
    """
    try:
        out = _glm_chat(_DECOMP_PROMPT.format(n=max_sub, q=question),
                        temperature=0.0, cfg=cfg)
    except Exception:
        return [question]

    lines = []
    for raw in out.splitlines():
        line = raw.strip()
        line = re.sub(r'^[-*•\d]+[.、)\s]*', '', line).strip()   # 去编号/项目符号
        if len(line) >= 4:
            lines.append(line)
    if not lines:
        return [question]

    joined = " ".join(lines).lower()
    lost = [t for t in protected_terms(question) if t.lower() not in joined]
    if lost:
        warnings.warn(f"分解丢失受保护词 {lost}，退回原问题", RuntimeWarning, stacklevel=2)
        return [question]

    return lines[:max_sub]


def answer(query: str, docs: list[dict],
           cfg: RAGConfig = DEFAULT_CONFIG) -> tuple[str, list[dict]]:
    """拼 context + 生成答案，返回 (答案, 来源列表)"""
    context = "\n\n".join(
        f"[{c.get('source', '?')} 片段{c.get('chunk_id', '?')}]\n{c['text']}"
        for c in docs
    )

    mode = (getattr(cfg, "prompt_mode", "v1") or "v1").lower()
    if mode == "grounded":
        # 实测（EXPERIMENTS §9.4）：资料里有 ssh-copy-id、myid、数据倾斜实测，
        # 模型却答成"资源不足/网络瓶颈"式通识。差别不在资料，在这几句约束。
        maxc = getattr(cfg, "max_answer_chars", 0) or 600
        prompt = f"""你是严谨的助教，只能用【参考资料】里的内容回答。

【参考资料】
{context}

【问题】{query}

【作答规则】
1. 先在资料里找与问题直接对应的段落，答案只讲这些段落里的东西。
2. 资料里出现的命令、文件路径、配置键、主机名、端口、参数值必须原样引用，
   不许替换成 user@node_ip、xxx 这类占位符，也不许省略。
3. 资料只覆盖问题的一部分时，**先把覆盖到的那部分答出来**，再用一句话说明哪部分资料未涉及；
   不要用"笔记里没提到"开头，更不要因为缺一小块就整段拒答。
   资料给了某一步却没给这一步的命令时，写"资料未给出该步的命令"，不要拿通识的替代流程顶上
   （资料说逐节点改 zoo.cfg，就不要编 tar + scp 整目录分发）。
4. 禁止"以下是一些常见的原因"式罗列；总长 {maxc} 字以内，一句话能说清就一句话。
5. 资料结论与通行说法不一致时，以资料为准，并说明这是资料里的实测结论。
6. 答案里不要出现"片段123"这类编号，出处由程序统一附在末尾。

【回答】"""
    else:
        prompt = f"""你是严谨的助教。只根据【参考资料】回答用户问题。
资料中没有的内容，明确说"笔记里没提到"，不要编造。

【参考资料】
{context}

【问题】{query}

【回答】"""
    cap = getattr(cfg, "max_answer_chars", 0)
    # 实测 960 token 出了 1021 字（约 1.06 字/token），原来的 1.6 系数等于没卡
    mt = int(cap * 1.0) if cap else None
    ans = _glm_chat(prompt, temperature=cfg.temperature, cfg=cfg, max_tokens=mt)

    sources = [{
        "file": c.get("source", "?"),
        "chunk": c.get("chunk_id", "?"),
        "score": c.get("rerank_score", c.get("score", "?")),
        "snippet": c["text"][:60] + "...",
    } for c in docs]

    return ans, sources


_HEDGE = ("没提到", "没有提到", "未提及", "无法回答", "资料中没有")


def _head_refusal(ans: str, n: int = 120) -> bool:
    """只看开头 n 字。全文出现"没提到"会把"X 没提到，但 Y 可见"这种半推诿也判成拒答。"""
    return any(h in ans[:n] for h in _HEDGE)


def answer_retry(query: str, docs: list[dict],
                 cfg: RAGConfig = DEFAULT_CONFIG) -> tuple[str, list[dict], int]:
    """answer() 的兜底版：开头就拒答时，用同一批资料重问一次"先摘原句再作答"。

    实测（EXPERIMENTS §9.6）：glm-4-air 60 题里 3 题头部拒答（Q44/47/52）。
    Q44 的 gold 给了 `hdfs dfs -ls /data/student`（诊断表里到底有没有数据），
    Q52 的 gold 讲了"看趋势不看绝对值"，资料并非无料，只是没有"结论句"，模型就整段拒了。
    """
    ans, sources = answer(query, docs, cfg=cfg)
    if not _head_refusal(ans):
        return ans, sources, 0

    context = "\n\n".join(
        f"[{c.get('source', '?')} 片段{c.get('chunk_id', '?')}]\n{c['text']}"
        for c in docs
    )
    maxc = getattr(cfg, "max_answer_chars", 0) or 600
    prompt = f"""你是严谨的助教，只能用【参考资料】里的内容回答。

【参考资料】
{context}

【问题】{query}

【做法】
1. 先逐条摘出资料里与问题**直接相关**的原句，命令、路径、配置键、主机名、数值一律原样抄，不许改写。
2. 再用这些原句组织答案；资料只解释了一半就答那一半，缺的部分用一句话说明。
3. 只有当资料里一句相关的话都摘不出来时，才可以写"笔记里没提到"。
4. 不要在开头下"没提到"的结论；不要输出"片段123"这类编号。
5. 总长 {maxc} 字以内，禁止"以下是一些常见的原因"式罗列。

【回答】"""
    ans2 = _glm_chat(prompt, temperature=cfg.temperature, cfg=cfg,
                     max_tokens=int(maxc) if maxc else None)
    # 重试仍拒答就取更长的一条：至少没丢掉原来那点内容
    return (ans2 if len(ans2) > len(ans) else ans), sources, 1


def full_answer(question: str, kb: dict,
                cfg: RAGConfig = DEFAULT_CONFIG) -> dict:
    """一键问答：重写 → 检索 → 生成，返回结构化结果"""
    rewritten = rewrite_query(question, cfg=cfg)
    docs = search(rewritten, kb, cfg=cfg)
    ans, sources = answer(question, docs, cfg=cfg)
    return {
        "question": question,
        "rewritten": rewritten,
        "answer": ans,
        "sources": sources,
    }


if __name__ == "__main__":
    from loader import build_index
    from retriever import search

    kb = build_index()
    q = "Kafka 的 LEO 和 HW 是什么？"
    result = full_answer(q, kb)
    print(f"原问题: {q}")
    print(f"重写后: {result['rewritten']}\n")
    print(f"答案: {result['answer']}\n")
    print("来源:")
    for s in result["sources"]:
        print(f"  {s}")
