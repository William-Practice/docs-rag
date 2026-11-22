"""向量扫描加速层的离线自检：numpy 矩阵路径必须与纯 Python 路径同序同分。

不调用 embedding / rerank API —— query 向量直接传入。
"""

import os
import random
import sys
import tempfile
import time

os.environ.setdefault("ZHIPU_API_KEY", "stub-for-offline-test")
_KB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _KB)
sys.path.insert(0, os.path.dirname(_KB))

import retriever as R  # noqa: E402

ok = fail = 0


def check(name, cond, extra=""):
    global ok, fail
    if cond:
        ok += 1
        print(f"  ✓ {name}")
    else:
        fail += 1
        print(f"  ✗ {name} {extra}")


def make_chunks(n, dim, seed=7):
    rng = random.Random(seed)
    return [{"text": f"chunk{i}", "vec": [rng.uniform(-1, 1) for _ in range(dim)]}
            for i in range(n)]


def cosine01(a, b):
    from embedding_utils import cosine_similarity
    return cosine_similarity(a, b)


print("向量加速层自检")
check("numpy 可用", R._np is not None, "→ 跳过全部 numpy 断言")

if R._np is not None:
    chunks = make_chunks(400, 64)
    q = chunks[37]["vec"]

    # ① 小 k：同序
    py = R._vector_rank("q", chunks, q_vec=q, top_n=25)
    np_ = R._vector_rank("q", chunks, q_vec=q, top_n=25, kb={"chunks": chunks})
    check("top-25 下标一致", [i for i, _ in py] == [i for i, _ in np_],
          f"py={[i for i,_ in py][:6]} np={[i for i,_ in np_][:6]}")
    maxdiff = max(abs(a[1] - b[1]) for a, b in zip(py, np_))
    check("分数偏差 < 1e-6", maxdiff < 1e-6, f"max={maxdiff:.2e}")

    # ② 分数映射与 cosine_similarity 一致（都是 (cos+1)/2）
    check("分数量纲与 cosine_similarity 一致",
          abs(np_[0][1] - cosine01(q, chunks[np_[0][0]]["vec"])) < 1e-6)

    # ③ top_n 大于块数：返回全部，且按分数降序
    full = R._vector_rank("q", chunks, q_vec=q, top_n=9999, kb={"chunks": chunks})
    check("top_n>n 时返回全部", len(full) == len(chunks))
    check("全部结果非升序", all(full[j][1] >= full[j + 1][1] for j in range(len(full) - 1)))

    # ④ 同分时按下标升序（造 3 个完全相同的块）
    tie = make_chunks(5, 32)
    tie[1]["vec"] = list(tie[3]["vec"])
    tie[2]["vec"] = list(tie[3]["vec"])
    tied = R._vector_rank("q", tie, q_vec=tie[3]["vec"], top_n=5, kb={"chunks": tie})
    tied_ids = [i for i, _ in tied]
    check("同分块按下标升序", tied_ids[:3] == [1, 2, 3], f"got={tied_ids[:3]}")

    # ⑤ kb=None 时退回纯 Python，不抛错
    plain = R._vector_rank("q", chunks, q_vec=q, top_n=10)
    check("kb=None 退回纯 Python 且同序", [i for i, _ in plain] == [i for i, _ in np_[:10]])

    # ⑥ .npy 缓存：写入后第二次走 mmap
    with tempfile.TemporaryDirectory() as td:
        kb = {"chunks": chunks,
              "meta": {"config": {"persist_dir": td, "kb_name": "t"}}}
        R._MAT_CACHE.clear()
        first = R._vector_rank("q", chunks, q_vec=q, top_n=10, kb=kb)
        cached = os.path.join(td, "t.vec.npy")
        check(".npy 缓存已生成", os.path.exists(cached))
        R._MAT_CACHE.clear()
        second = R._vector_rank("q", chunks, q_vec=q, top_n=10, kb=kb)
        check("二次加载结果一致", [i for i, _ in first] == [i for i, _ in second])

        # ⑦ 矩阵尺寸不符/文件损坏时不能让检索崩
        with open(cached, "wb") as f:
            f.write(b"not a npy")
        R._MAT_CACHE.clear()
        third = R._vector_rank("q", chunks, q_vec=q, top_n=10, kb=kb)
        check("损坏缓存自动回退不崩", [i for i, _ in third] == [i for i, _ in first])

    # ⑧ 速度：2311 × 1024（真实规模量级，合成向量）
    big = make_chunks(2311, 1024, seed=11)
    qb = big[100]["vec"]
    t = time.perf_counter()
    R._vector_rank("q", big, q_vec=qb, top_n=10)
    py_ms = (time.perf_counter() - t) * 1000
    kbb = {"chunks": big, "meta": {"config": {"persist_dir": tempfile.gettempdir(), "kb_name": "speedtest"}}}
    R._vector_rank("q", big, q_vec=qb, top_n=10, kb=kbb)          # 预热含建矩阵
    times = []
    for _ in range(5):
        t = time.perf_counter()
        R._vector_rank("q", big, q_vec=qb, top_n=10, kb=kbb)
        times.append((time.perf_counter() - t) * 1000)
    np_ms = sorted(times)[len(times) // 2]
    check("2311×1024 上 numpy 快 20 倍以上", py_ms / np_ms > 20,
          f"py={py_ms:.1f}ms np={np_ms:.2f}ms ratio={py_ms/np_ms:.0f}x")
    print(f"    实测：纯 Python {py_ms:.1f} ms → numpy {np_ms:.2f} ms（{py_ms/np_ms:.0f}×）")

print(f"\n通过 {ok} / {ok + fail}")
sys.exit(0 if fail == 0 else 1)
