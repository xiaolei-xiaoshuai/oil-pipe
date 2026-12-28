#!/usr/bin/env python3
"""快速扫描 top-k 对 recall/precision/F1 的影响（只算检索指标，不跑 LLM）。

用同一份干净索引 + 14 条 golden set，对 retriever 直连路径扫 k=1..8，
找出 precision 达标（>=0.7）且 recall 不掉的最优 k。
"""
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

# 用与索引一致的规则 chunker 仅为构建 BM25 内存索引（doc_id 口径不受 contextual 影响）
chunker = ContextualChunker(chunk_size=512, chunk_overlap=50, use_contextual=False, use_hype=False)
p = RAGPipeline(chunker=chunker)
p.ensure_retriever_ready()

samples = json.load(open(os.path.join(os.path.dirname(__file__), "golden_set_curated.json"), encoding="utf-8"))["samples"]

MAX_K = 8
# 先一次检索取 MAX_K，再对每个 k 截取前 k 计算指标（避免重复检索）
per_sample_ranked = []
for s in samples:
    results = p.retriever.retrieve(s["query"], top_k=MAX_K, use_hybrid=True)
    ids = []
    for r in results:
        d = str(r.doc_id)
        if d not in ids:
            ids.append(d)
    per_sample_ranked.append((s["gold_docs"], ids))

print(f"{'k':>3} | {'recall':>7} | {'precision':>9} | {'F1':>7}")
print("-" * 34)
best = None
for k in range(1, MAX_K + 1):
    rs, ps = [], []
    for gold, ids in per_sample_ranked:
        topk = set(ids[:k])
        g = set(gold)
        rs.append(len(topk & g) / len(g) if g else 0)
        ps.append(len([d for d in ids[:k] if d in g]) / k)
    recall = sum(rs) / len(rs)
    precision = sum(ps) / len(ps)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    print(f"{k:>3} | {recall:>7.3f} | {precision:>9.3f} | {f1:>7.3f}")
    if precision >= 0.7 and (best is None or f1 > best[1]):
        best = (k, f1, recall, precision)
print("-" * 34)
if best:
    print(f"推荐 k={best[0]} (precision={best[3]:.3f}>=0.7, recall={best[2]:.3f}, F1={best[1]:.3f})")
else:
    print("无 k 在 top-8 内同时满足 precision>=0.7，需考虑 rerank 阈值/降权")
