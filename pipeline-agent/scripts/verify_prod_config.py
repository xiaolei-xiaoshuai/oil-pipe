#!/usr/bin/env python3
"""固化 .env 生产配置验证：不手动 override 任何组件开关，直接 load_dotenv 读 .env。

与 ablation_rerank_graph.py 的区别：
  - 旧脚本手动 override 入库/检索干扰开关 + RAG_MAX_DOCS_IN_CONTEXT=5；
  - 本脚本**完全按 .env 实际值跑**（包括 RAG_QUESTION_REFINE / RAG_AUTO_ROUTE /
    RAG_USE_RELEVANCE_FEEDBACK / RAG_LLM_EXTRACT / RAG_DISTILL_EXPERT_GRAPH 等 hooks），
    仅设置 SKIP_STARTUP_WARMUP=true 避免启动预热。
  - RAG_MAX_DOCS_IN_CONTEXT=1（.env 生产值，precision 优先）。

验证目标：
  1. 打印 settings 实际加载的 7 个关键开关，确认与 .env 一致；
  2. 确认 rerank 真生效（rag_config.reranker 状态 + 模型加载日志）；
  3. 跑 14 条全量（golden_set_curated.json），输出 recall/precision/F1/延迟/异常；
  4. 3 条因果类问题（G-E4 / G-E5 / CASE-1）的 top-5 doc 序列 + graph 腿证据；
  5. 结果存 scripts/verify_prod_config.json。

全程本地 Gemma 4（oMLX 8199）+ 本地 bge 向量 + Milvus Lite（19530）。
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

# ---- 步骤 1：确认实际加载的开关值（不得 override）----
EXPECTED = {
    "RAG_MULTI_QUERY": False,
    "RAG_DECOMPOSE": False,
    "RAG_HYDE": False,
    "RAG_GRAPH_COMMUNITY": True,
    "RAG_GRAPH_EDGE_VECTORS": True,
    "RAG_USE_RERANKING": True,
    "RAG_MAX_DOCS_IN_CONTEXT": 8,  # F 改动：.env 从 4 放宽到 8（OPS-2 gold 在 top-10 缺失，需 max_docs=8 兜底）
}
print("=== 实际加载的开关值（load_dotenv 读 .env）===")
mismatches = []
for key, expected in EXPECTED.items():
    actual = getattr(settings, key)
    ok = actual == expected
    if not ok:
        mismatches.append((key, actual, expected))
    print(f"  settings.{key} = {actual!r}  (期望 {expected!r}) {'✓' if ok else '✗ MISMATCH'}", flush=True)
print("  .env 中不变的 hooks（确认原样保留）:", flush=True)
for key in (
    "RAG_QUESTION_REFINE",
    "RAG_AUTO_ROUTE",
    "RAG_USE_RELEVANCE_FEEDBACK",
    "RAG_LLM_EXTRACT",
    "RAG_DISTILL_EXPERT_GRAPH",
    "RAG_SELF_QUERY",
    "RAG_CONTEXT_COMPRESS",
):
    print(f"  settings.{key} = {getattr(settings, key)!r}", flush=True)
assert not mismatches, f"开关值与 .env 不一致: {mismatches}"
print("  全部一致 ✓", flush=True)

# ---- 步骤 2：确认 rerank 真生效 ----
rcfg = rag_config.reranker
from src.rag.reranker import get_reranker

rer = get_reranker()
rer._load_model()  # 预加载，避免首条样本延迟被算进评测
print(
    f"\nrerank 状态: enabled={rcfg['enabled']} model={rcfg['model']} threshold={rcfg['threshold']} "
    f"| RERANKER_MODE={getattr(settings, 'RERANKER_MODE', 'api')} "
    f"| reranker={type(rer).__name__} model_loaded={rer._model is not None}",
    flush=True,
)
assert rcfg["enabled"] and rer._model is not None, "rerank 未生效，终止！"

from src.rag.contextual_chunker import ContextualChunker
from src.rag.pipeline import RAGPipeline

p = RAGPipeline(
    chunker=ContextualChunker(
        chunk_size=rag_config.chunking["chunk_size"],
        chunk_overlap=rag_config.chunking["chunk_overlap"],
        use_contextual=False,
        use_hype=False,
    )
)
p.ensure_retriever_ready()

sys.path.insert(0, os.path.dirname(__file__))
from eval_ragas_metrics import context_recall, context_precision

samples = json.load(open(os.path.join(os.path.dirname(__file__), "golden_set_curated.json"), encoding="utf-8"))["samples"]
assert len(samples) == 14, f"golden set 应为 14 条，实际 {len(samples)}"

# 因果类问题：G-E4 压力下降 / G-E5 水合物冰堵 / CASE-1 输量下降
CAUSAL_IDS = ["G-E4", "G-E5", "CASE-1"]

# ---- 步骤 3：跑 14 条全量 ----
print(f"\n=== 14 条全量评测（.env 生产配置，max_docs={settings.RAG_MAX_DOCS_IN_CONTEXT}）===")
results, causal_traces, errors, lats = [], {}, 0, []
for s in samples:
    t0 = time.time()
    try:
        resp = p.retrieve(s["query"], top_k=5, skip_self_rag=True)
        ids = []
        for src in resp.sources or []:
            d = str(src.get("doc_id", ""))
            if d and not d.startswith("graph_") and d not in ids:
                ids.append(d)
        recall_v = context_recall(ids, s["gold_docs"], 5)
        precision_v = context_precision(ids, s["gold_docs"], 5)
        results.append(dict(
            sample_id=s["id"],
            recall=recall_v,
            precision=precision_v,
            top1=ids[0] if ids else "-",
            hit_top1=ids[0] in set(s["gold_docs"]) if ids else False,
        ))
        if s["id"] in CAUSAL_IDS:
            causal_traces[s["id"]] = dict(
                query=s["query"],
                top5=[
                    {
                        "rank": i + 1,
                        "doc_id": str(src.get("doc_id", "")),
                        "doc_title": src.get("doc_title", ""),
                        "source": src.get("source", ""),
                        "category": src.get("category", ""),
                        "score": round(float(src.get("score", 0.0)), 4),
                        "is_graph": str(src.get("doc_id", "")).startswith("graph_"),
                    }
                    for i, src in enumerate((resp.sources or [])[:5])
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
                should_fallback=resp.should_fallback,
                retrieval_quality=resp.retrieval_quality.value if resp.retrieval_quality else None,
            )
    except Exception as exc:  # noqa: BLE001
        errors += 1
        results.append(dict(sample_id=s["id"], recall=0.0, precision=0.0, error=str(exc)))
        print(f"  {s['id']} ERROR: {exc}", flush=True)
    lat = time.time() - t0
    lats.append(lat)
    print(f"  {s['id']:<8} recall={results[-1]['recall']:.2f} precision={results[-1]['precision']:.2f} in {lat:.2f}s", flush=True)

n = len(results)
avg_recall = sum(r["recall"] for r in results) / n
avg_precision = sum(r["precision"] for r in results) / n
avg_f1 = (
    2 * avg_precision * avg_recall / (avg_precision + avg_recall)
    if avg_precision + avg_recall
    else 0
)
avg_top1_hits = sum(1 for r in results if r.get("hit_top1"))
avg_lat = sum(lats) / len(lats)
max_lat = max(lats)

print(
    f"\nprod_config | recall={avg_recall:.3f} precision={avg_precision:.3f} F1={avg_f1:.3f} "
    f"| top1命中={avg_top1_hits}/14 | avg={avg_lat:.2f}s max={max_lat:.2f}s | errors={errors}",
    flush=True,
)

# ---- 步骤 4：因果类问题 graph 腿证据 ----
print("\n=== 因果类问题 top-5 序列（graph 腿检查）===")
for cid in CAUSAL_IDS:
    tr = causal_traces.get(cid, {})
    print(f"\n[{cid}] {tr.get('query', '')}")
    for item in tr.get("top5", []):
        flag = "  <== graph 腿" if item["is_graph"] else ""
        print(
            f"  {item['rank']}. {item['doc_id']:<14} | {item['doc_title']} | source={item['source']} "
            f"| cat={item['category']} | score={item['score']}{flag}",
            flush=True,
        )
    gi = tr.get("graph_items", [])
    print(f"  graph 腿命中数(sources): {len(gi)} | metadata.graph_results={tr.get('graph_results_count')} | planned_routes={tr.get('planned_routes')}")
    for t in tr.get("agentic_trace") or []:
        print(f"    trace[{t.get('route')}] results={t.get('result_count')} quality={t.get('quality_after')} continue={t.get('continue_next')} details={t.get('details')}")
    if gi:
        print(f"    graph 预览: {gi[0]['preview']!r}")

# ---- 对比旧 ablation_rerank_graph（max_docs=5, F1=0.746）----
print("\n=== 与旧 ablation_rerank_graph（max_docs=5）对比 ===")
old = json.load(open(os.path.join(os.path.dirname(__file__), "ablation_rerank_graph.json"), encoding="utf-8"))
old_f1 = old["f1"]
old_recall = old["recall"]
old_precision = old["precision"]
old_avg_lat = old["avg_latency"]
old_max_lat = old["max_latency"]
print(f"  旧 rerank+graph（手动开关,max_docs=5）: recall={old_recall:.3f} precision={old_precision:.3f} F1={old_f1:.3f} | avg={old_avg_lat:.2f}s max={old_max_lat:.2f}s")
print(f"  本次 prod_config（.env,max_docs=1）:    recall={avg_recall:.3f} precision={avg_precision:.3f} F1={avg_f1:.3f} | avg={avg_lat:.2f}s max={max_lat:.2f}s")
delta_f1 = avg_f1 - old_f1
delta_prec = avg_precision - old_precision
delta_reca = avg_recall - old_recall
delta_lat = avg_lat - old_avg_lat
print(f"  Δ F1={delta_f1:+.3f}  Δprecision={delta_prec:+.3f}  Δrecall={delta_reca:+.3f}  Δavg_latency={delta_lat:+.2f}s")
# 逐样本对比
print("  逐样本对比（旧→新）：")
old_by_id = {r["sample_id"]: r for r in old["per_sample"]}
for r in results:
    o = old_by_id.get(r["sample_id"], {})
    print(
        f"    {r['sample_id']:<8} recall {o.get('recall',0):.2f}→{r['recall']:.2f} "
        f"precision {o.get('precision',0):.2f}→{r['precision']:.2f} "
        f"top1={'✓' if r.get('hit_top1') else '✗'}"
    )

# ---- 步骤 5：存结果 ----
out = dict(
    name="prod_config",
    timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
    note="load_dotenv 读 .env，不手动 override 任何组件开关（SKIP_STARTUP_WARMUP 除外）",
    config=dict(
        RAG_MULTI_QUERY=getattr(settings, "RAG_MULTI_QUERY"),
        RAG_DECOMPOSE=getattr(settings, "RAG_DECOMPOSE"),
        RAG_HYDE=getattr(settings, "RAG_HYDE"),
        RAG_GRAPH_COMMUNITY=getattr(settings, "RAG_GRAPH_COMMUNITY"),
        RAG_GRAPH_EDGE_VECTORS=getattr(settings, "RAG_GRAPH_EDGE_VECTORS"),
        RAG_USE_RERANKING=getattr(settings, "RAG_USE_RERANKING"),
        RAG_MAX_DOCS_IN_CONTEXT=getattr(settings, "RAG_MAX_DOCS_IN_CONTEXT"),
        RAG_QUESTION_REFINE=getattr(settings, "RAG_QUESTION_REFINE"),
        RAG_AUTO_ROUTE=getattr(settings, "RAG_AUTO_ROUTE"),
        RAG_USE_RELEVANCE_FEEDBACK=getattr(settings, "RAG_USE_RELEVANCE_FEEDBACK"),
        RAG_LLM_EXTRACT=getattr(settings, "RAG_LLM_EXTRACT"),
        RAG_DISTILL_EXPERT_GRAPH=getattr(settings, "RAG_DISTILL_EXPERT_GRAPH"),
        RAG_SELF_QUERY=getattr(settings, "RAG_SELF_QUERY"),
        RAG_CONTEXT_COMPRESS=getattr(settings, "RAG_CONTEXT_COMPRESS"),
        reranker=rcfg,
    ),
    recall=avg_recall,
    precision=avg_precision,
    f1=avg_f1,
    top1_hits=avg_top1_hits,
    avg_latency=avg_lat,
    max_latency=max_lat,
    errors=errors,
    per_sample=results,
    causal_traces=causal_traces,
    comparison_with_old=dict(
        old_recall=old_recall,
        old_precision=old_precision,
        old_f1=old_f1,
        old_avg_latency=old_avg_lat,
        old_max_latency=old_max_lat,
        delta_f1=delta_f1,
        delta_precision=delta_prec,
        delta_recall=delta_reca,
        delta_avg_latency=delta_lat,
        note="旧 ablation_rerank_graph.json 为手动 override 入库干扰开关 + max_docs=5 的消融配置",
    ),
)
save_to = os.path.join(os.path.dirname(__file__), "verify_prod_config.json")
json.dump(out, open(save_to, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"\n结果已保存: {save_to}", flush=True)
