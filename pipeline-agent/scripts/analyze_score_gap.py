#!/usr/bin/env python3
"""分析 hybrid 检索 top-k 的分数断层，为自适应截断提供依据。"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["SKIP_STARTUP_WARMUP"] = "true"
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
from src.config import settings
settings.RAG_LLM_EXTRACT = False
settings.RAG_DISTILL_EXPERT_GRAPH = False
settings.RAG_QUESTION_REFINE = False
from src.rag.contextual_chunker import ContextualChunker
from src.rag.pipeline import RAGPipeline

p = RAGPipeline(chunker=ContextualChunker(chunk_size=512, chunk_overlap=50, use_contextual=False, use_hype=False))
p.ensure_retriever_ready()
samples = json.load(open(os.path.join(os.path.dirname(__file__), "golden_set_curated.json"), encoding="utf-8"))["samples"]

for s in samples:
    results = p.retriever.retrieve(s["query"], top_k=6, use_hybrid=True)
    gold = set(s["gold_docs"])
    parts = []
    for i, r in enumerate(results[:5]):
        d = str(r.doc_id)[:8]
        sc = getattr(r, "score", 0) or getattr(r, "hybrid_score", 0) or 0
        hit = "G" if d in {g[:8] for g in gold} else "."
        parts.append(f"{i+1}:{d}({hit}){sc:.3f}")
    print(f"{s['id']:>6} | " + " ".join(parts))
