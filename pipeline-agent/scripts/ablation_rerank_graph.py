#!/usr/bin/env python3
"""单一组合消融测试：rerank + graph（多路/分解/假想答案全关）。

背景：逐组件消融（ablation_components_rerank_on.py）得出"rerank + 图 RAG，
关多路/分解/假想答案"为最佳组合。本脚本单独固化该配置做 14 条全量验证，
并额外检查 3 条因果类问题（G-E1 机封泄漏 / G-E4 压力下降 / CASE-1 输量下降）
的 top-5 来源序列，确认 graph 腿真的生效（非空转）。

开关：
  RAG_MULTI_QUERY=False  RAG_DECOMPOSE=False  RAG_HYDE=False
  RAG_GRAPH_COMMUNITY=True  RAG_GRAPH_EDGE_VECTORS=True
  RAG_USE_RERANKING=True（rerank 模型本地已缓存）  RAG_MAX_DOCS_IN_CONTEXT=5
结果存 scripts/ablation_rerank_graph.json。全程本地 Gemma 4 + bge + Milvus Lite。
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["SKIP_STARTUP_WARMUP"] = "true"
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from src.config import settings, rag_config

# 评测期间固化（与 ablation_components_rerank_on.py 一致）
settings.RAG_LLM_EXTRACT = False
settings.RAG_DISTILL_EXPERT_GRAPH = False
settings.RAG_QUESTION_REFINE = False
settings.RAG_SELF_QUERY = False
settings.RAG_CONTEXT_COMPRESS = False
settings.RAG_MAX_DOCS_IN_CONTEXT = 5

# ---- 目标组合配置：rerank + graph，多路/分解/假想答案全关 ----
CONFIG = dict(
    multi_query=False,
    decompose=False,
    hyde=False,
    graph_community=True,
    graph_edge_vectors=True,
)

settings.RAG_MULTI_QUERY = CONFIG["multi_query"]
settings.RAG_DECOMPOSE = CONFIG["decompose"]
settings.RAG_HYDE = CONFIG["hyde"]
settings.RAG_GRAPH_COMMUNITY = CONFIG["graph_community"]
settings.RAG_GRAPH_EDGE_VECTORS = CONFIG["graph_edge_vectors"]
assert settings.RAG_USE_RERANKING is True, "rerank 必须保持开启"

from src.rag.contextual_chunker import ContextualChunker
from src.rag.pipeline import RAGPipeline
from src.rag.reranker import get_reranker

rcfg = rag_config.reranker
rer = get_reranker()
rer._load_model()
print(
    f"rerank 状态: enabled={rcfg['enabled']} model={rcfg['model']} threshold={rcfg['threshold']} "
    f"| reranker={type(rer).__name__} model_loaded={rer._model is not None}",
    flush=True,
)
assert rcfg["enabled"] and rer._model is not None, "rerank 未生效，终止！"

p = RAGPipeline(
    chunker=ContextualChunker(chunk_size=512, chunk_overlap=50, use_contextual=False, use_hype=False)
)
p.ensure_retriever_ready()

sys.path.insert(0, os.path.dirname(__file__))
from eval_ragas_metrics import context_recall, context_precision

samples = json.load(open(os.path.join(os.path.dirname(__file__), "golden_set_curated.json"), encoding="utf-8"))["samples"]
CAUSAL_IDS = ["G-E1", "G-E4", "CASE-1"]

print(f"rerank+graph 组合测试开始：{len(samples)} 条样本", flush=True)
results, causal_traces, errors = [], {}, 0
for s in samples:
    t0 = time.time()
    try:
        resp = p.retrieve(s["query"], top_k=5, skip_self_rag=True)
        ids = []
        for src in resp.sources or []:
            d = str(src.get("doc_id", ""))
            if d and not d.startswith("graph_") and d not in ids:
                ids.append(d)
        results.append(dict(
            sample_id=s["id"],
            recall=context_recall(ids, s["gold_docs"], 5),
            precision=context_precision(ids, s["gold_docs"], 5),
        ))
        if s["id"] in CAUSAL_IDS:
            causal_traces[s["id"]] = dict(
                query=s["query"],
                top5=[
                    {
                        "doc_id": str(src.get("doc_id", "")),
                        "doc_title": src.get("doc_title", ""),
                        "source": src.get("source", ""),
                        "category": src.get("category", ""),
                        "score": round(float(src.get("score", 0.0)), 4),
                    }
                    for src in (resp.sources or [])
                ],
                graph_items=[
                    {
                        "doc_id": str(src.get("doc_id", "")),
                        "source": src.get("source", ""),
                        "preview": src.get("content_preview", "")[:120],
                    }
                    for src in (resp.sources or [])
                    if str(src.get("doc_id", "")).startswith("graph_")
                ],
                graph_results_count=(resp.metadata or {}).get("graph_results"),
                planned_routes=[r.get("route") for r in (resp.metadata or {}).get("planned_routes") or []],
                agentic_trace=(resp.metadata or {}).get("agentic_trace"),
            )
    except Exception as exc:  # noqa: BLE001
        errors += 1
        causal_traces.setdefault(s["id"], {})["error"] = str(exc) if s["id"] in CAUSAL_IDS else None
        results.append(dict(sample_id=s["id"], recall=0.0, precision=0.0, error=str(exc)))
        print(f"  {s['id']} ERROR: {exc}", flush=True)
    lat = time.time() - t0
    results[-1]["latency"] = lat
    print(f"  {s['id']:<8} recall/precision done in {lat:.2f}s", flush=True)
lats = [r["latency"] for r in results]
recall = sum(r["recall"] for r in results) / len(results)
precision = sum(r["precision"] for r in results) / len(results)
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
print(
    f"rerank_graph | recall={recall:.3f} precision={precision:.3f} F1={f1:.3f} "
    f"| avg={sum(lats)/len(lats):.2f}s max={max(lats):.2f}s | errors={errors}",
    flush=True,
)

# 因果类问题 graph 腿检查
print("\n=== 因果类问题 top-5 序列（graph 腿检查）===")
for cid in CAUSAL_IDS:
    tr = causal_traces.get(cid, {})
    print(f"\n[{cid}] {tr.get('query', '')}")
    if tr.get("error"):
        print(f"  ERROR: {tr['error']}")
        continue
    for i, item in enumerate(tr.get("top5", []), 1):
        flag = "  <== graph 腿" if str(item["doc_id"]).startswith("graph_") else ""
        print(
            f"  {i}. {item['doc_id']} | {item['doc_title']} | source={item['source']} "
            f"| score={item['score']}{flag}"
        )
    gi = tr.get("graph_items", [])
    print(f"  graph 腿命中数(sources): {len(gi)} | metadata.graph_results={tr.get('graph_results_count')} | planned_routes={tr.get('planned_routes')}")
    for t in tr.get("agentic_trace") or []:
        print(f"    trace[{t.get('route')}] results={t.get('result_count')} quality={t.get('quality_after')} details={t.get('details')}")
    if gi:
        print(f"    graph 预览: {gi[0]['preview']!r}")

out = dict(
    name="rerank_graph",
    config=dict(
        RAG_MULTI_QUERY=False, RAG_DECOMPOSE=False, RAG_HYDE=False,
        RAG_GRAPH_COMMUNITY=True, RAG_GRAPH_EDGE_VECTORS=True,
        RAG_USE_RERANKING=True, RAG_MAX_DOCS_IN_CONTEXT=5,
    ),
    recall=recall, precision=precision, f1=f1,
    avg_latency=sum(lats) / len(lats), max_latency=max(lats), errors=errors,
    per_sample=results,
    causal_traces=causal_traces,
)
save_to = os.path.join(os.path.dirname(__file__), "ablation_rerank_graph.json")
json.dump(out, open(save_to, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"\n结果已保存: {save_to}", flush=True)
