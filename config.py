"""
config.py — ① 配置层：所有模型/路径/参数集中管理

P0 改造（2026-11-06）
- 参数从"模块级常量"改为 RAGConfig 数据类：可由 JSON / 命令行注入，
  消融实验（chunk_size、rerank 开关等）不必再改源码重跑
- 保留模块级常量名（CHUNK_SIZE 等），旧脚本 `from config import *` 照常工作
- 新增 index_signature()：只挑"影响索引内容"的参数做指纹，
  改 temperature 之类不会误触发重建
"""

import os
import json
import argparse
from dataclasses import dataclass, replace as _dc_replace, asdict, fields

_HERE = os.path.dirname(os.path.abspath(__file__))


def load_env(path: str | None = None):
    """极简 .env 加载器（无第三方依赖）"""
    path = path or os.path.join(_HERE, ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


load_env()

# === 智谱服务端 ===
LLM_BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"
LLM_API_KEY = os.getenv("ZHIPU_API_KEY", "")
RERANK_URL = os.getenv("ZHIPU_RERANK_URL", "https://open.bigmodel.cn/api/paas/v4/rerank")


@dataclass(frozen=True)
class RAGConfig:
    """一次实验的全部可调参数。不可变，用 .replace() 派生变体。"""

    # —— 切分（影响索引）——
    chunk_size: int = 500
    chunk_overlap: int = 50
    # 遇到 markdown 标题强制收尾，保证一块只属一个小节（见 loader._blocks 注释）
    heading_aware: bool = True
    # —— 检索（影响索引的只有 embed_*）——
    # vector 保持历史默认；bm25 只走本地稀疏检索；hybrid 用两路排名做 RRF。
    retrieval_mode: str = "vector"
    # 定稿口径是 50：10 条候选池会把跨文档题的第二个目标挡在外面（EXPERIMENTS §9.4）
    recall_k: int = 50
    # hybrid 的救援通道：两路各自的前 N 名无条件进池，不参与 RRF 打分。
    # 原因见 EXPERIMENTS §9：单路头部在 RRF 里只值 1/(k+1)，会被双路中游挤掉。
    rescue_k: int = 0
    # 最终条数里同一篇文献最多占几条（0=不限制）。跨文档题常因 top_n 被同一篇占满而漏目标。
    max_per_source: int = 0
    # 3 条在精排后结构性不够用（gold 常在第 4–8 名），实测 ctx 1.000→0.250
    rerank_top_n: int = 10
    # 送给 rerank 的文本是否带来源与章节前缀。
    # 500 字切分会把"这段属于哪一节"切丢，精排于是只能按字面打分，
    # 遇到跨文档题就分不清"讲 Kafka 分区数的段落"和"讲 Flink 并行度的段落"。
    rerank_context: bool = False
    # 精排后按分数截断：只留 rerank_score >= 该比例 × 最高分（0=关）。
    # 起因：Q59 答案把 ZooKeeper datadir、Kafka log.dirs、VirtualBox vboxdrv
    # 全当成 MCP 起不来的原因 —— top_n=10 里混进了不相干的块，模型照单全收。
    min_score_ratio: float = 0.0
    embed_model: str = "embedding-2"
    embed_dim: int = 1024
    # 建库时一次请求送几条。逐块发会打满每分钟配额（1200+ 块直接 429），
    # 批量把请求数压到 1/16，配合 embed_many 的退避即可稳定建库。
    embed_batch: int = 16
    # —— 排序 / 生成 ——
    rerank_model: str = "rerank-pro"
    # 原默认 glm-4v-flash 是个视觉模型，靠"字符/秒"选出来的；12-06 用 air 重测：
    # 60 题生成 p50 14.77 → 2.84 s，锚点/技术记号不降反升（EXPERIMENTS §9.6）
    llm_model: str = "glm-4-air"
    temperature: float = 0.0
    max_answer_chars: int = 0
    # off / plain / protected / strict —— 实测 plain 是负收益且占 69% 时延，默认关
    rewrite_mode: str = "off"
    # v1 = 原始"只根据参考资料"；grounded = 要求原样引用命令/路径/主机名，禁止通识补齐
    prompt_mode: str = "grounded"
    # —— 路径 ——
    kb_name: str = "personal_notes"
    docs_dir: str = os.path.join(_HERE, "docs")
    persist_dir: str = os.path.join(_HERE, "kb_store")

    # ── 派生量 ──
    def store_path(self) -> str:
        return os.path.join(self.persist_dir, f"{self.kb_name}.json")

    def index_signature(self) -> dict:
        """决定'要不要重建索引'的参数子集。改 temperature 不该触发重建。"""
        return {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "heading_aware": self.heading_aware,
            "embed_model": self.embed_model,
            "embed_dim": self.embed_dim,
        }

    # ── 构造 ──
    def replace(self, **kw) -> "RAGConfig":
        return _dc_replace(self, **kw)

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RAGConfig":
        d = {k: v for k, v in d.items() if not k.startswith("_")}  # 允许 _comment 之类注释键
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"未知配置项: {sorted(unknown)}；可用项: {sorted(known)}")
        return cls(**d)

    @classmethod
    def from_json(cls, path: str) -> "RAGConfig":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def merged(self, override: "RAGConfig | dict | None") -> "RAGConfig":
        """把 override（dict 或另一个 RAGConfig）叠到自己上面"""
        if override is None:
            return self
        d = override if isinstance(override, dict) else override.as_dict()
        return self.replace(**d)


DEFAULT_CONFIG = RAGConfig()


# ── 向后兼容：旧代码 `from config import CHUNK_SIZE` 仍可用 ──
CHUNK_SIZE = DEFAULT_CONFIG.chunk_size
CHUNK_OVERLAP = DEFAULT_CONFIG.chunk_overlap
RECALL_K = DEFAULT_CONFIG.recall_k
RERANK_TOP_N = DEFAULT_CONFIG.rerank_top_n
EMBED_MODEL = DEFAULT_CONFIG.embed_model
EMBED_DIM = DEFAULT_CONFIG.embed_dim
RERANK_MODEL = DEFAULT_CONFIG.rerank_model
LLM_MODEL = DEFAULT_CONFIG.llm_model
DOCS_DIR = DEFAULT_CONFIG.docs_dir
PERSIST_DIR = DEFAULT_CONFIG.persist_dir
KB_NAME = DEFAULT_CONFIG.kb_name


# ── 命令行注入 ──
def add_config_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """给脚本挂上统一的 --config / 单项覆盖参数"""
    g = p.add_argument_group("配置")
    g.add_argument("--config", metavar="JSON", help="配置文件路径，覆盖默认值")
    g.add_argument("--chunk-size", type=int)
    g.add_argument("--chunk-overlap", type=int)
    g.add_argument("--heading-aware", dest="heading_aware", action="store_true", default=None)
    g.add_argument("--no-heading-aware", dest="heading_aware", action="store_false")
    g.add_argument("--recall-k", type=int)
    g.add_argument("--rescue-k", type=int, help="hybrid 单路头部直达条数（0=关）")
    g.add_argument("--max-per-source", type=int, help="最终条数里同篇最多占几条（0=不限）")
    g.add_argument("--retrieval-mode", choices=["vector", "bm25", "hybrid"])
    g.add_argument("--rerank-top-n", type=int)
    g.add_argument("--min-score-ratio", type=float,
                   help="精排后只留分数 >= 该比例×最高分 的块（0=关）")
    g.add_argument("--rerank-context", dest="rerank_context", action="store_true", default=None,
                   help="rerank 输入带 source/section 前缀")
    g.add_argument("--no-rerank-context", dest="rerank_context", action="store_false")
    g.add_argument("--rerank-model")
    g.add_argument("--llm-model")
    g.add_argument("--temperature", type=float)
    g.add_argument("--prompt-mode", choices=["v1", "grounded"])
    g.add_argument("--max-answer-chars", type=int, help="答案软上限，0=不限")
    g.add_argument("--kb-name")
    g.add_argument("--docs-dir")
    g.add_argument("--persist-dir")
    return p


def config_from_args(args, base: RAGConfig = DEFAULT_CONFIG) -> RAGConfig:
    """先读 --config 文件，再用命令行单项覆盖"""
    cfg = base
    if getattr(args, "config", None):
        cfg = cfg.merged(RAGConfig.from_json(args.config))
    pairs = {
        "chunk_size": "chunk_size", "chunk_overlap": "chunk_overlap",
        "heading_aware": "heading_aware",
        "recall_k": "recall_k", "rerank_top_n": "rerank_top_n",
        "rescue_k": "rescue_k", "max_per_source": "max_per_source",
        "rerank_context": "rerank_context",
        "min_score_ratio": "min_score_ratio",
        "retrieval_mode": "retrieval_mode",
        "rerank_model": "rerank_model", "llm_model": "llm_model",
        "temperature": "temperature", "kb_name": "kb_name",
        "prompt_mode": "prompt_mode", "max_answer_chars": "max_answer_chars",
        "docs_dir": "docs_dir", "persist_dir": "persist_dir",
    }
    kw = {k: getattr(args, k) for k in pairs if getattr(args, k, None) is not None}
    return cfg.replace(**kw)


def require_api_key():
    if not LLM_API_KEY:
        raise ValueError("缺少 ZHIPU_API_KEY，请在 .env 或环境变量中设置")
    return LLM_API_KEY


if __name__ == "__main__":
    cfg = DEFAULT_CONFIG
    print(f"chunk_size   = {cfg.chunk_size}  overlap = {cfg.chunk_overlap}")
    print(f"retrieval    = {cfg.retrieval_mode}")
    print(f"recall_k     = {cfg.recall_k}   rerank_top_n = {cfg.rerank_top_n}")
    print(f"embed_model  = {cfg.embed_model} ({cfg.embed_dim} 维)")
    print(f"rerank_model = {cfg.rerank_model}")
    print(f"llm_model    = {cfg.llm_model}")
    print(f"docs_dir     = {cfg.docs_dir}")
    print(f"store_path   = {cfg.store_path()}")
    print(f"API key      = {'已设置 (' + str(len(LLM_API_KEY)) + ' 字符)' if LLM_API_KEY else '❌ 未设置'}")
    print(f"index_sig    = {cfg.index_signature()}")
