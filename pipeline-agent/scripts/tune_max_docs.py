#!/usr/bin/env python3
"""扫描 RAG_MAX_DOCS_IN_CONTEXT 对 precision/recall 的影响（pipeline 模式，只算检索指标）。"""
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
sys.path.insert(0, os.path.dirname(__file__))
from eval_ragas_metrics import retrieve_doc_ranked, context_recall, context_precision
samples = json.load(open(os.path.join(os.path.dirname(__file__), "golden_set_curated.json"), encoding="utf-8"))["samples"]

print(f"{'max_docs':>8} | {'recall':>7} | {'precision':>9} | {'F1':>7}")
print("-" * 40)
for md in [1, 2, 3, 5]:
    settings.RAG_MAX_DOCS_IN_CONTEXT = md
    rs, ps = [], []
    for s in samples:
        ranked = retrieve_doc_ranked(p, s["query"], 5, "pipeline")
        rs.append(context_recall(ranked, s["gold_docs"], 5))
        ps.append(context_precision(ranked, s["gold_docs"], 5))
    recall = sum(rs) / len(rs)
    precision = sum(ps) / len(ps)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    flag = " <-- 达标" if precision >= 0.7 and recall >= 0.7 else ""
    print(f"{md:>8} | {recall:>7.3f} | {precision:>9.3f} | {f1:>7.3f}{flag}")
