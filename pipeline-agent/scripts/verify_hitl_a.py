#!/usr/bin/env python3
"""A 项（HITL 超时下限 max(30,·)→max(0,·)）效果验证。

读 .env 不手动 override 组件开关；复用 verify_prod_config.py 的 14 条全量逻辑，
额外打印 settings.QUESTION_REFINE_HITL_TIMEOUT 实际值 + 跑 1 条看日志 HITL 超时实际值。
结果存 scripts/verify_hitl_a.json。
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

# ---- 步骤 1：实际加载的 HITL 超时 ----
from src.rag.question_refiner import _hitl_timeout_seconds

env_raw = os.environ.get("QUESTION_REFINE_HITL_TIMEOUT", "<unset>")
eff_timeout = _hitl_timeout_seconds()
print("=== HITL 超时效验 ===")
print(f"  .env QUESTION_REFINE_HITL_TIMEOUT raw = {env_raw!r}")
print(f"  代码生效值 _hitl_timeout_seconds()     = {eff_timeout}  (A 改动前被 max(30,·) 钳到 30，应真为 5)", flush=True)
assert str(env_raw) == "5" and eff_timeout == 5, f"未确认 5 秒生效: raw={env_raw!r} eff={eff_timeout}"

# ---- 步骤 2：rerank 预加载 + pipeline ----
rcfg = rag_config.reranker
from src.rag.reranker import get_reranker

rer = get_reranker()
rer._load_model()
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

# ---- 步骤 3：先跑 1 条，看日志 HITL 超时实际值 ----
log_path = os.path.join(os.path.dirname(__file__), "..", "logs", "agent.log")
log_path = os.path.abspath(log_path)
log_size_before = os.path.getsize(log_path)
print(f"\n=== 单条 HITL 超时验证（先跑 {samples[0]['id']}）===")
first = samples[0]
t0 = time.time()
resp = p.retrieve(first["query"], top_k=5, skip_self_rag=True)
first_lat = time.time() - t0
print(f"  {first['id']} in {first_lat:.2f}s", flush=True)

# 读日志增量
with open(log_path, "r", encoding="utf-8", errors="replace") as f:
    f.seek(log_size_before)
    inc = f.read()
hitl_lines = [ln for ln in inc.splitlines() if "QuestionRefiner" in ln or "HITL" in ln]
print("  单条日志（QuestionRefiner/HITL 相关行）:", flush=True)
for ln in hitl_lines[:20]:
    print(f"    {ln}", flush=True)
# 证据：HITL 超时降级时，日志行应显示 "HITL 超时（第 N 轮）"
hitl_timeout_in_logs = any("HITL 超时" in ln for ln in hitl_lines)
print(f"\n  HITL 超时降级出现在日志: {hitl_timeout_in_logs}")

# ---- 步骤 4：跑剩余 13 条 ----
print("\n=== 14 条全量评测 ===")
results, errors, lats = [], 0, []

# 第 1 条
ids = []
for src in resp.sources or []:
    d = str(src.get("doc_id", ""))
    if d and not d.startswith("graph_") and d not in ids:
        ids.append(d)
results.append(dict(
    sample_id=first["id"],
    recall=context_recall(ids, first["gold_docs"], 5),
    precision=context_precision(ids, first["gold_docs"], 5),
    top1=ids[0] if ids else "-",
    hit_top1=ids[0] in set(first["gold_docs"]) if ids else False,
))
lats.append(first_lat)
print(f"  {first['id']:<8} recall={results[-1]['recall']:.2f} precision={results[-1]['precision']:.2f} in {first_lat:.2f}s", flush=True)

for s in samples[1:]:
    t0 = time.time()
    try:
        resp2 = p.retrieve(s["query"], top_k=5, skip_self_rag=True)
        ids = []
        for src in resp2.sources or []:
            d = str(src.get("doc_id", ""))
            if d and not d.startswith("graph_") and d not in ids:
                ids.append(d)
        results.append(dict(
            sample_id=s["id"],
            recall=context_recall(ids, s["gold_docs"], 5),
            precision=context_precision(ids, s["gold_docs"], 5),
            top1=ids[0] if ids else "-",
            hit_top1=ids[0] in set(s["gold_docs"]) if ids else False,
        ))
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
    f"\nHITL_A | recall={avg_recall:.3f} precision={avg_precision:.3f} F1={avg_f1:.3f} "
    f"| top1命中={avg_top1_hits}/14 | avg={avg_lat:.2f}s max={max_lat:.2f}s | errors={errors}",
    flush=True,
)

# ---- 步骤 5：与上次（HITL=30 + max_docs=2）对比 ----
prev = json.load(open(os.path.join(os.path.dirname(__file__), "verify_prod_config_hitl5_maxdocs2.json"), encoding="utf-8"))
print("\n=== 与上次 verify_prod_config_hitl5_maxdocs2.json（HITL=5 钳到 30s + max_docs=2）对比 ===")
print(f"  上次: recall={prev['recall']:.3f} precision={prev['precision']:.3f} F1={prev['f1']:.3f} | top1={prev['top1_hits']}/14 | avg={prev['avg_latency']:.2f}s max={prev['max_latency']:.2f}s | errors={prev['errors']}")
print(f"  本次: recall={avg_recall:.3f} precision={avg_precision:.3f} F1={avg_f1:.3f} | top1={avg_top1_hits}/14 | avg={avg_lat:.2f}s max={max_lat:.2f}s | errors={errors}")
delta_f1 = avg_f1 - prev["f1"]
delta_prec = avg_precision - prev["precision"]
delta_reca = avg_recall - prev["recall"]
delta_lat = avg_lat - prev["avg_latency"]
print(f"  Δ F1={delta_f1:+.3f}  Δprecision={delta_prec:+.3f}  Δrecall={delta_reca:+.3f}  Δavg_latency={delta_lat:+.2f}s")
print("  逐样本（上次 recall/precision/top1 → 本次 recall/precision/top1）：")
prev_by_id = {r["sample_id"]: r for r in prev["per_sample"]}
for r in results:
    o = prev_by_id.get(r["sample_id"], {})
    print(
        f"    {r['sample_id']:<8} recall {o.get('recall', 0):.2f}→{r['recall']:.2f} "
        f"precision {o.get('precision', 0):.2f}→{r['precision']:.2f} "
        f"top1 {o.get('top1','-')}→{r.get('top1','-')}",
        flush=True,
    )

# ---- 步骤 6：存结果 ----
out = dict(
    name="verify_hitl_a",
    timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
    note="A 项验证：_hitl_timeout_seconds() 下限 max(0,·)，.env=5 真生效；复用 verify_prod_config.py 14 条逻辑，结果存 verify_hitl_a.json",
    config=dict(
        question_refine_hitl_timeout_env_raw=env_raw,
        question_refine_hitl_timeout_effective=eff_timeout,
        RAG_MAX_DOCS_IN_CONTEXT=getattr(settings, "RAG_MAX_DOCS_IN_CONTEXT"),
        RAG_QUESTION_REFINE=getattr(settings, "RAG_QUESTION_REFINE"),
        RAG_AUTO_ROUTE=getattr(settings, "RAG_AUTO_ROUTE"),
        RAG_USE_RERANKING=getattr(settings, "RAG_USE_RERANKING"),
    ),
    first_sample_hitl_log_lines=hitl_lines[:20],
    hitl_timeout_in_logs=hitl_timeout_in_logs,
    recall=avg_recall,
    precision=avg_precision,
    f1=avg_f1,
    top1_hits=avg_top1_hits,
    avg_latency=avg_lat,
    max_latency=max_lat,
    errors=errors,
    per_sample=results,
    comparison_with_prev=dict(
        prev_recall=prev["recall"],
        prev_precision=prev["precision"],
        prev_f1=prev["f1"],
        prev_top1_hits=prev["top1_hits"],
        prev_avg_latency=prev["avg_latency"],
        prev_max_latency=prev["max_latency"],
        prev_errors=prev["errors"],
        delta_f1=delta_f1,
        delta_precision=delta_prec,
        delta_recall=delta_reca,
        delta_avg_latency=delta_lat,
        note="上次 verify_prod_config_hitl5_maxdocs2.json：HITL_TIMEOUT .env=5 但代码 max(30,·) 钳到 30s，max_docs=2",
    ),
)
save_to = os.path.join(os.path.dirname(__file__), "verify_hitl_a.json")
json.dump(out, open(save_to, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"\n结果已保存: {save_to}", flush=True)
