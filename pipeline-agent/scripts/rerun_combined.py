#!/usr/bin/env python3
"""只跑 combined 配置（修 rerank 后）：multi_query+decompose+hyde+graph 全开，
本地 bge-reranker-base 真正生效。14 条全量，输出 recall/precision/F1/延迟/异常数。
结果保存 scripts/ablation_combined_rerank.json。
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

# 评测期间固化（与 ablation_components.py 完全一致）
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

sys.path.insert(0, os.path.dirname(__file__))
from eval_ragas_metrics import context_recall, context_precision

samples = json.load(open(os.path.join(os.path.dirname(__file__), "golden_set_curated.json"), encoding="utf-8"))["samples"]

# 只跑 combined
COMBINED = dict(multi_query=True, decompose=True, hyde=True,
                graph_community=True, graph_edge_vectors=True)

# 确认 rerank 开启（.env RAG_USE_RERANKING=true）
assert settings.RAG_USE_RERANKING, "RAG_USE_RERANKING 必须为 true"


def apply(cfg):
    settings.RAG_MULTI_QUERY = cfg["multi_query"]
    settings.RAG_DECOMPOSE = cfg["decompose"]
    settings.RAG_HYDE = cfg["hyde"]
    settings.RAG_GRAPH_COMMUNITY = cfg["graph_community"]
    settings.RAG_GRAPH_EDGE_VECTORS = cfg["graph_edge_vectors"]


def run(name, cfg, limit=14):
    apply(cfg)
    rs, ps, lat, errors = [], [], [], 0
    per_sample = []
    for s in samples[:limit]:
        t0 = time.time()
        try:
            resp = p.retrieve(s["query"], top_k=5, skip_self_rag=True)
            ids = []
            for src in resp.sources or []:
                d = str(src.get("doc_id", ""))
                if d and not d.startswith("graph_") and d not in ids:
                    ids.append(d)
            r = context_recall(ids, s["gold_docs"], 5)
            pp = context_precision(ids, s["gold_docs"], 5)
            rs.append(r)
            ps.append(pp)
            per_sample.append({"id": s.get("id"), "recall": round(r, 3), "precision": round(pp, 3), "top5": ids[:5]})
        except Exception as exc:  # noqa: BLE001
            errors += 1
            print(f"  [{name}] {s.get('id')} ERROR: {exc}", flush=True)
            per_sample.append({"id": s.get("id"), "error": str(exc)})
        lat.append(time.time() - t0)
    recall = sum(rs) / len(rs) if rs else 0
    precision = sum(ps) / len(ps) if ps else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    print(
        f"{name:>12} | recall={recall:.3f} precision={precision:.3f} F1={f1:.3f} "
        f"| avg={sum(lat)/len(lat):.2f}s max={max(lat):.2f}s | errors={errors}",
        flush=True,
    )
    return dict(name=name, recall=recall, precision=precision, f1=f1,
                avg_latency=sum(lat)/len(lat), max_latency=max(lat), errors=errors,
                per_sample=per_sample)


if __name__ == "__main__":
    limit = int(os.environ.get("ABLATION_LIMIT", "14"))
    print(f"combined 重跑（修 rerank 后）：{limit} 条样本，本地 Gemma 4 + bge + Milvus Lite + bge-reranker-base", flush=True)
    result = run("combined", COMBINED, limit)
    out = os.path.join(os.path.dirname(__file__), "ablation_combined_rerank.json")
    json.dump(result, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"结果已保存: {out}", flush=True)
