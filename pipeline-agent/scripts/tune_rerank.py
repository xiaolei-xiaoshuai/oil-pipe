#!/usr/bin/env python3
"""扫描 RERANKER_THRESHOLD 对 pipeline 检索指标的影响（只算检索，不跑 LLM judge）。

对同一 golden set，注入不同阈值的 Reranker 到 RAGPipeline，
在 skip_self_rag 模式走混合检索+rerank，统计 recall/precision/F1。
"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["SKIP_STARTUP_WARMUP"] = "true"

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from src.config import settings, rag_config

settings.RAG_LLM_EXTRACT = False
settings.RAG_DISTILL_EXPERT_GRAPH = False
settings.RAG_QUESTION_REFINE = False

from src.rag.contextual_chunker import ContextualChunker
from src.rag.pipeline import RAGPipeline
from src.rag.reranker import get_reranker

chunker = ContextualChunker(chunk_size=512, chunk_overlap=50, use_contextual=False, use_hype=False)
p = RAGPipeline(chunker=chunker)
p.ensure_retriever_ready()

samples = json.load(open(os.path.join(os.path.dirname(__file__), "golden_set_curated.json"), encoding="utf-8"))["samples"]
K = 5

# 直接对 hybrid retriever 结果做 rerank（复刻 pipeline._run_hybrid_route 的核心）
from src.rag.reranker import Reranker

for threshold in [0.3, 0.5, 0.7, 0.85, 0.9]:
    rr = Reranker(threshold=threshold)
    rs, ps = [], []
    for s in samples:
        cands = p.retriever.retrieve(s["query"], top_k=15, use_hybrid=True)
        reranked = rr.rerank(s["query"], cands, top_k=K)
        ids = []
        for x in reranked:
            d = str(x.doc_id)
            if d not in ids:
                ids.append(d)
        gold = set(s["gold_docs"])
        topk = set(ids[:K])
        rs.append(len(topk & gold) / len(gold) if gold else 0)
        ps.append(len([d for d in ids[:K] if d in gold]) / K)
    recall = sum(rs) / len(rs)
    precision = sum(ps) / len(ps)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    print(f"threshold={threshold:<4} recall={recall:.3f} precision={precision:.3f} F1={f1:.3f}")
