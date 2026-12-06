"""
tools/rebuild_index.py — 重建索引（建库的 429 已在 loader / embedding_utils 里解决）

历史
    第一版想在这里给 embed 套退避，但逐块请求本身就会打满配额——退避救不回
    "1200 块要点 1200 次"这个量级。真正的修法在 embedding_utils.embed_many：
    一次请求送 embed_batch 条，1264 块只需 79 次请求，429 也按常态退避。
    于是这个脚本退回成"选配置 + 打印签名 + 调 build_index"，不再复制落盘逻辑。

用法（仓库根目录）：
    python tools/rebuild_index.py --config configs/v2_tier1_c1000.json
    python tools/rebuild_index.py --config configs/v2_tier1.json
"""

import argparse
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from config import RAGConfig      # noqa: E402
from loader import build_index    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(_ROOT, "configs", "v2_tier1.json"))
    args = ap.parse_args()

    cfg = RAGConfig.from_json(args.config)
    print(f"建库 {cfg.kb_name}: chunk={cfg.chunk_size} overlap={cfg.chunk_overlap} "
          f"heading_aware={cfg.heading_aware} embed_batch={cfg.embed_batch}", flush=True)
    print(f"  签名 {cfg.index_signature()}", flush=True)

    t0 = time.perf_counter()
    kb = build_index(cfg, verbose=True)
    meta = kb.get("meta") or {}
    print(f"\n完成：{len(kb['chunks'])} 块 · {time.perf_counter() - t0:.0f}s · "
          f"embed {meta.get('embed_seconds')}s")
    print(f"落盘签名 {meta.get('index_signature')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
