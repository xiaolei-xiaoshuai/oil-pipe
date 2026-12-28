#!/usr/bin/env python3
"""全量重建干净知识库索引：向量 + BM25 + 文档图 + 社区 + revision。

前置：已运行 scripts/clean_knowledge_base.py 清理测试文档。
用法：HF_HUB_OFFLINE=1 .venv/bin/python scripts/rebuild_clean_index.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))


def main() -> int:
    t0 = time.time()
    from src.rag.knowledge_registry import get_knowledge_registry

    reg = get_knowledge_registry()
    print("[rebuild] 开始全量重建（recreate=True）...", flush=True)
    report = reg.rebuild_index(recreate=True)
    print(f"[rebuild] 完成: {report}  耗时={time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
