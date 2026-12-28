#!/usr/bin/env python3
"""逐条诊断：对比 baseline vs multi_query vs hyde 的检索结果 diff，
定位"扩展组件为什么没生效/反而稀释"。

输出每条问题：
  - 各配置 top-5 命中的 doc_id 序列
  - gold 在 top-5 的排名（baseline vs 扩展后）
  - 扩展配置多召回了哪些"非 gold" doc（噪声来源）
  - 扩展配置实际生成的 query 串（看 expand/decompose/hyde 到底生成了什么）

全程本地 Gemma 4 + bge + Milvus Lite。只取 4 条代表样本，快。
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["SKIP_STARTUP_WARMUP"] = "true"
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from src.config import settings

# 与消融一致：关闭入库 hook、SelfQuery、压缩；不截断文档
settings.RAG_LLM_EXTRACT = False
settings.RAG_DISTILL_EXPERT_GRAPH = False
settings.RAG_QUESTION_REFINE = False
settings.RAG_SELF_QUERY = False
settings.RAG_CONTEXT_COMPRESS = False
settings.RAG_MAX_DOCS_IN_CONTEXT = 5

from src.rag.contextual_chunker import ContextualChunker
from src.rag.pipeline import RAGPipeline

p = RAGPipeline(
    chunker=ContextualChunker(chunk_size=512, chunk_overlap=50, use_contextual=False, use_hype=False)
)
p.ensure_retriever_ready()

samples = json.load(open(os.path.join(os.path.dirname(__file__), "golden_set_curated.json"), encoding="utf-8"))["samples"]

# 选 4 条：1 条单 gold 高频命中（G-E1）、1 条双 gold（G-E6）、1 条公式（FML-1）、1 条案例（CASE-1）
PICK = ["G-E1", "G-E6", "FML-1", "CASE-1"]
by_id = {s["id"]: s for s in samples}
picks = [by_id[i] for i in PICK if i in by_id]

CONFIGS = {
    "baseline": dict(multi_query=False, decompose=False, hyde=False, graph_community=False, graph_edge_vectors=False),
    "multi_query": dict(multi_query=True, decompose=False, hyde=False, graph_community=False, graph_edge_vectors=False),
    "hyde": dict(multi_query=False, decompose=False, hyde=True, graph_community=False, graph_edge_vectors=False),
}


def apply(cfg):
    settings.RAG_MULTI_QUERY = cfg["multi_query"]
    settings.RAG_DECOMPOSE = cfg["decompose"]
    settings.RAG_HYDE = cfg["hyde"]
    settings.RAG_GRAPH_COMMUNITY = cfg["graph_community"]
    settings.RAG_GRAPH_EDGE_VECTORS = cfg["graph_edge_vectors"]


def top5_doc_seq(resp):
    ids = []
    for src in resp.sources or []:
        d = str(src.get("doc_id", ""))
        if d and not d.startswith("graph_") and d not in ids:
            ids.append(d)
    return ids[:5]


for s in picks:
    print(f"\n{'='*78}\n问题 {s['id']}: {s['query'][:50]}\ngold_docs = {s['gold_docs']}\n{'='*78}")
    seqs = {}
    for name, cfg in CONFIGS.items():
        apply(cfg)
        t0 = time.time()
        resp = p.retrieve(s["query"], top_k=5, skip_self_rag=True)
        lat = time.time() - t0
        seq = top5_doc_seq(resp)
        seqs[name] = seq
        gold = set(s["gold_docs"])
        # gold 在 top-5 的排名（0-based，未命中为 None）
        gold_rank = None
        for i, d in enumerate(seq):
            if d in gold:
                gold_rank = i
                break
        marker = "HIT" if gold_rank is not None else "MISS"
        print(f"\n  [{name}] ({lat:.1f}s) {marker} gold_rank={gold_rank}")
        print(f"    top-5 doc 序列: {seq}")
        # 扩展配置：列出相对 baseline 多召回的非 gold doc（噪声）
        if name != "baseline":
            base_set = set(seqs["baseline"])
            new_docs = [d for d in seq if d not in base_set]
            new_docs_nongold = [d for d in new_docs if d not in gold]
            print(f"    相比 baseline 新增 doc: {new_docs}")
            print(f"    其中非 gold（噪声）  : {new_docs_nongold}")

# 额外：打印 expand/decompose/hyde 对 1 条问题实际生成的 query 串
print(f"\n{'='*78}\n附：QueryRewriter 对 '{picks[0]['query'][:30]}' 实际生成的查询串\n{'='*78}")
qr = p.query_rewriter
q0 = picks[0]["query"]
for label, fn in [
    ("expand (B1)", lambda: qr.expand(q0, n=3)),
    ("decompose (B2)", lambda: qr.decompose(q0)),
    ("hyde (B3)", lambda: qr.hyde(q0)),
]:
    try:
        out = fn()
        print(f"\n  {label}:\n    {out}")
    except Exception as exc:  # noqa: BLE001
        print(f"\n  {label}: ERROR {exc}")
print("\n诊断完成。")
