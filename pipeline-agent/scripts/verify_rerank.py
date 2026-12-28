#!/usr/bin/env python3
"""验证 rerank 修复后真的生效：跑 G-E1 一条，对比 有/无 rerank 的 top-5 doc 序列。

全程本地 Gemma 4（oMLX 8199）+ 本地 bge 向量模型 + Milvus Lite + 本地 bge-reranker。
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["SKIP_STARTUP_WARMUP"] = "true"
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from src.config import settings, rag_config

# 评测期间固化（与 ablation_components.py 一致）
settings.RAG_LLM_EXTRACT = False
settings.RAG_DISTILL_EXPERT_GRAPH = False
settings.RAG_QUESTION_REFINE = False
settings.RAG_SELF_QUERY = False
settings.RAG_CONTEXT_COMPRESS = False
settings.RAG_MAX_DOCS_IN_CONTEXT = 5  # 不截断，观察原始召回

from src.rag.contextual_chunker import ContextualChunker
from src.rag.pipeline import RAGPipeline

p = RAGPipeline(
    chunker=ContextualChunker(chunk_size=512, chunk_overlap=50, use_contextual=False, use_hype=False)
)
p.ensure_retriever_ready()

QUERY = "离心泵机械密封泄漏、端面烧蚀发亮该怎么处理？"

reranker = p.reranker
print(f"\n=== Reranker 实例: {type(reranker).__name__} (model={getattr(reranker,'model_name','?')}) ===", flush=True)

def top5_docs(resp):
    ids = []
    for src in resp.sources or []:
        d = str(src.get("doc_id", ""))
        if d and not d.startswith("graph_") and d not in ids:
            ids.append(d)
    return ids[:5]


# ---------- 1) 无 rerank（RAG_USE_RERANKING=False）----------
settings.RAG_USE_RERANKING = False
rag_config._cache = getattr(rag_config, "_cache", {})
# 直接操作 Reranker 实例的 enabled 标志，确保 rerank() 走 _convert_results 降级路径
reranker.enabled = False
print("\n>>> [A] RERANK OFF  (reranker.enabled=False)", flush=True)
resp_off = p.retrieve(QUERY, top_k=5, skip_self_rag=True)
docs_off = top5_docs(resp_off)
print(f"    top-5 docs (no rerank): {docs_off}", flush=True)

# ---------- 2) 有 rerank（RAG_USE_RERANKING=True，加载本地 bge-reranker-base）----------
settings.RAG_USE_RERANKING = True
reranker.enabled = True
# 重置模型为 None 强制重新加载，确认能离线加载本地缓存
reranker._model = None
reranker._tokenizer = None
print("\n>>> [B] RERANK ON  (reranker.enabled=True, 加载 BAAI/bge-reranker-base)", flush=True)
resp_on = p.retrieve(QUERY, top_k=5, skip_self_rag=True)
docs_on = top5_docs(resp_on)
print(f"    top-5 docs (with rerank): {docs_on}", flush=True)

# 检查模型是否真的加载成功（非 None）
loaded = reranker._model is not None
print(f"\n=== 模型加载状态: {'成功' if loaded else '失败(None→静默降级)'} ===", flush=True)

print("\n=== 对比 ===", flush=True)
print(f"  no-rerank:  {docs_off}")
print(f"  with-rerank:{docs_on}")
print(f"  top-5 序列变化: {'是' if docs_off != docs_on else '否（相同）'}", flush=True)
changed = docs_off != docs_on

# 打印 rerank 日志里的关键行（模型加载 INFO / 降级 ERROR）
import logging
print("\n=== 检查 logs/agent.log 最近 rerank 相关日志 ===", flush=True)
log_path = os.path.join(os.path.dirname(__file__), "..", "logs", "agent.log")
if os.path.exists(log_path):
    with open(log_path, encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    hits = [l for l in lines if ("重排序" in l or "rerank" in l.lower() or "重排" in l)]
    for l in hits[-12:]:
        print("  ", l.rstrip(), flush=True)
else:
    print("  (logs/agent.log 不存在)")

sys.exit(0 if loaded else 1)
