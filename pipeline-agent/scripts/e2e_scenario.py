#!/usr/bin/env python3
"""端到端真实场景验证：本地 Gemma 4 + 本地 bge 向量 + Milvus Lite。

走完整 RAGPipeline（查询扩展/图/生成），打印每步结果，观察真实答案质量与链路健康。
"""
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["SKIP_STARTUP_WARMUP"] = "true"
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from src.config import settings

settings.RAG_LLM_EXTRACT = False
settings.RAG_DISTILL_EXPERT_GRAPH = False
settings.RAG_QUESTION_REFINE = False
settings.RAG_SELF_QUERY = False
settings.RAG_CONTEXT_COMPRESS = False
settings.RAG_MAX_DOCS_IN_CONTEXT = 3
# 真实场景：全组件开
settings.RAG_MULTI_QUERY = True
settings.RAG_DECOMPOSE = True
settings.RAG_HYDE = True
settings.RAG_GRAPH_COMMUNITY = True
settings.RAG_GRAPH_EDGE_VECTORS = True

from src.rag.contextual_chunker import ContextualChunker
from src.rag.pipeline import RAGPipeline

p = RAGPipeline(
    chunker=ContextualChunker(chunk_size=512, chunk_overlap=50, use_contextual=False, use_hype=False)
)
p.ensure_retriever_ready()

QUESTIONS = [
    "离心泵机械密封泄漏、端面烧蚀发亮该怎么处理？切换备用泵后还要做什么？",
    "泵站出口压力数小时内持续下降、流量不变，可能是什么原因？如何诊断处置？",
    "雷诺数怎么计算？流态怎么判断？摩阻损失和它有什么关系？",
]

for i, q in enumerate(QUESTIONS, 1):
    print(f"\n{'=' * 70}\n场景 {i}: {q}\n{'=' * 70}", flush=True)
    t0 = time.time()
    try:
        resp = p.retrieve(q, top_k=5, skip_self_rag=True)
        print(f"[决策] {resp.decision} | 质量={resp.retrieval_quality.value} | 应降级={resp.should_fallback}", flush=True)
        if resp.query_rewritten:
            print(f"[改写] {resp.query_rewritten}", flush=True)
        print("[来源]", flush=True)
        for s in resp.sources or []:
            print(f"  - {s['doc_id'][:12]} {s['doc_title'][:35]} score={s.get('score',0):.3f}", flush=True)
        print(f"[上下文长度] {len(resp.context or '')} 字符", flush=True)
        print(f"[元数据] {resp.metadata}", flush=True)
        # 用 Gemma 4 基于上下文生成答案
        from src.llm import get_llm_client

        prompt = (
            "只依据下面的【上下文】回答问题。若上下文没有相关信息，明确说\"上下文未提供相关信息\"，不要编造。\n"
            f"问题：{q}\n\n上下文：{(resp.context or '')[:3000]}\n\n回答："
        )
        answer = str(get_llm_client().complete(prompt, timeout=180) or "").strip()
        print(f"[Gemma 4 答案]\n{answer}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] {exc}", flush=True)
    print(f"[耗时] {time.time() - t0:.1f}s", flush=True)
