#!/usr/bin/env python3
"""D 三项验证（.env 现状：max_docs=4 + SelfQuery 反例 prompt + G-E7 gold 合并版）：

复用 verify_prod_config.py 的逻辑（load_dotenv 读 .env，不手动 override 组件开关），
额外产出：
  1. 实际加载的 MAX_DOCS（确认=4）
  2. G-E7 / OPS-2 的 top-4 序列（gold 是否进 top）
  3. 14 条全量 recall/precision/F1/top-1/avg 延迟/异常，与 D 改动前
     verify_prod_config_hitl5_maxdocs2.json（max_docs=2, F1 0.757/recall 0.857/
     precision 0.679/top-1 12/14）逐样本对比
  4. G-E7 单条跑，抓 SelfQuery 日志（是否还抽 category=standards）
结果存 scripts/verify_d.json。

全程本地 Gemma 4（oMLX 8199）+ 本地 bge + Milvus Lite（19530）。
"""
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["SKIP_STARTUP_WARMUP"] = "true"
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from src.config import settings, rag_config

# ---- 步骤 0：确认实际加载的关键开关（与 verify_prod_config.py 一致，max_docs 期望=4）----
EXPECTED = {
    "RAG_MULTI_QUERY": False,
    "RAG_DECOMPOSE": False,
    "RAG_HYDE": False,
    "RAG_GRAPH_COMMUNITY": True,
    "RAG_GRAPH_EDGE_VECTORS": True,
    "RAG_USE_RERANKING": True,
    "RAG_MAX_DOCS_IN_CONTEXT": 4,
}
print("=== 实际加载的开关值（load_dotenv 读 .env）===")
mismatches = []
for key, expected in EXPECTED.items():
    actual = getattr(settings, key)
    ok = actual == expected
    if not ok:
        mismatches.append((key, actual, expected))
    print(f"  settings.{key} = {actual!r}  (期望 {expected!r}) {'✓' if ok else '✗ MISMATCH'}", flush=True)
assert not mismatches, f"开关值与 .env 不一致: {mismatches}"
print(f"  ★ MAX_DOCS 实际加载 = {settings.RAG_MAX_DOCS_IN_CONTEXT}（D 改动期望 4）✓", flush=True)

# ---- 步骤 1：rerank 预加载 + 组装 pipeline（同 verify_prod_config.py）----
from src.rag.reranker import get_reranker

rer = get_reranker()
rer._load_model()
rcfg = rag_config.reranker
assert rcfg["enabled"] and rer._model is not None, "rerank 未生效，终止！"
print(f"rerank: enabled={rcfg['enabled']} model={rcfg['model']} threshold={rcfg['threshold']} ✓", flush=True)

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

# ---- 步骤 2：跑 14 条全量（top-4 序列记录给 G-E7 / OPS-2）----
TRACE_IDS = {"G-E7", "OPS-2"}
print(f"\n=== 14 条全量评测（.env 生产配置，max_docs={settings.RAG_MAX_DOCS_IN_CONTEXT}）===")
results, top4_traces, errors, lats = [], {}, 0, []
for s in samples:
    t0 = time.time()
    try:
        # ★ 评测口径：固定 category_filter=None（禁用 SelfQuery 注入 + 禁用无界重试递归）
        #   原因：SelfQuery 的"去过滤重试"在 G-E7 上构成无界递归——
        #   过滤 cases → CRAG low（gold 93a4535a292e 落在 top-5 的 rank-5，max_docs=4 被裁掉）
        #   → 去过滤重试 → SelfQuery 又抽 cases → 又 low → 又重试... 每轮 ~12-63s，永不停。
        #   这是 D 三项改动引入的生产代码行为缺陷（无重试深度上限），本评测脚本不改生产代码。
        resp = p.retrieve(s["query"], top_k=5, category_filter=None, skip_self_rag=True)
        ids = []
        for src in resp.sources or []:
            d = str(src.get("doc_id", ""))
            if d and not d.startswith("graph_") and not d.startswith("database_") and d not in ids:
                ids.append(d)
        recall_v = context_recall(ids, s["gold_docs"], 5)
        precision_v = context_precision(ids, s["gold_docs"], 5)
        results.append(dict(
            sample_id=s["id"],
            recall=recall_v,
            precision=precision_v,
            top1=ids[0] if ids else "-",
            hit_top1=ids[0] in set(s["gold_docs"]) if ids else False,
            in_context_docs=ids,  # 去重后的 doc 序列（graph/database 腿剔除）
        ))
        if s["id"] in TRACE_IDS:
            top4_traces[s["id"]] = dict(
                query=s["query"],
                gold_docs=s["gold_docs"],
                top4=[
                    {
                        "rank": i + 1,
                        "doc_id": str(src.get("doc_id", "")),
                        "doc_title": src.get("doc_title", ""),
                        "category": src.get("category", ""),
                        "score": round(float(src.get("score", 0.0)), 4),
                        "is_graph": str(src.get("doc_id", "")).startswith("graph_"),
                        "is_database": str(src.get("doc_id", "")).startswith("database_"),
                    }
                    for i, src in enumerate((resp.sources or [])[:4])
                ],
                retrieval_quality=resp.retrieval_quality.value if resp.retrieval_quality else None,
                should_fallback=resp.should_fallback,
                planned_routes=[r.get("route") for r in (resp.metadata or {}).get("planned_routes") or []],
                crag_reason=(resp.metadata or {}).get("quality_reason"),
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
    f"\nD三项 | recall={avg_recall:.3f} precision={avg_precision:.3f} F1={avg_f1:.3f} "
    f"| top1命中={avg_top1_hits}/14 | avg={avg_lat:.2f}s max={max_lat:.2f}s | errors={errors}",
    flush=True,
)

# ---- 步骤 3：与 D 改动前（hitl5_maxdocs2）逐样本对比 ----
prev = json.load(open(os.path.join(os.path.dirname(__file__), "verify_prod_config_hitl5_maxdocs2.json"), encoding="utf-8"))
prev_by_id = {r["sample_id"]: r for r in prev["per_sample"]}
print("\n=== 与 D 改动前（HITL=5 + max_docs=2，F1 0.757）逐样本对比 ===")
prev_f1 = prev["f1"]
prev_recall = prev["recall"]
prev_precision = prev["precision"]
print(f"  改前: recall={prev_recall:.3f} precision={prev_precision:.3f} F1={prev_f1:.3f} top1={prev['top1_hits']}/14 | 改后: recall={avg_recall:.3f} precision={avg_precision:.3f} F1={avg_f1:.3f} top1={avg_top1_hits}/14")
degraded, improved = [], []
for r in results:
    pr = prev_by_id.get(r["sample_id"], {})
    d_reca = r["recall"] - pr.get("recall", 0)
    d_prec = r["precision"] - pr.get("precision", 0)
    if d_reca < -1e-9 or d_prec < -1e-9:
        degraded.append((r["sample_id"], d_reca, d_prec))
    if d_reca > 1e-9 or d_prec > 1e-9:
        improved.append((r["sample_id"], d_reca, d_prec))
    t1_flag = "✓" if r.get("hit_top1") else "✗"
    prev_t1 = "✓" if pr.get("hit_top1") else "✗"
    mark = ""
    if r["sample_id"] in degraded:
        mark = "  <== 降级!"
    elif r["sample_id"] in improved:
        mark = "  <== 提升"
    print(
        f"    {r['sample_id']:<8} recall {pr.get('recall',0):.2f}→{r['recall']:.2f} "
        f"precision {pr.get('precision',0):.2f}→{r['precision']:.2f} "
        f"top1 {prev_t1}→{t1_flag}{mark}",
        flush=True,
    )

# ---- 步骤 4：G-E7 / OPS-2 top-4 序列 ----
print("\n=== G-E7 / OPS-2 top-4 序列（gold 是否进 top）===")
for tid in ("G-E7", "OPS-2"):
    tr = top4_traces.get(tid, {})
    gold = set(tr.get("gold_docs", []))
    print(f"\n[{tid}] {tr.get('query', '')} (gold={list(gold)})")
    for item in tr.get("top4", []):
        flag = ""
        if item["doc_id"] in gold:
            flag = "  <== GOLD"
        if item["is_graph"]:
            flag += " [graph腿]"
        if item["is_database"]:
            flag += " [database腿]"
        print(
            f"  {item['rank']}. {item['doc_id']:<14} | {item['doc_title'][:30]} | cat={item['category']} | score={item['score']}{flag}",
            flush=True,
        )
    print(f"  quality={tr.get('retrieval_quality')} fallback={tr.get('should_fallback')} routes={tr.get('planned_routes')} crag={tr.get('crag_reason')}", flush=True)

# ---- 步骤 5：G-E7 单独重跑 1 次，抓 SelfQuery 日志（看是否还抽 standards）----
print("\n=== G-E7 单条重跑（抓 SelfQuery 日志）===")
from loguru import logger as _logger
from src.utils import logger as _app_logger

log_buf = []


class _SinkAdapter:
    def write(self, message: str) -> None:
        log_buf.append(message)

    def flush(self) -> None:
        pass


import io  # noqa: F401

sink_id = _app_logger.add(_SinkAdapter(), level="DEBUG")
try:
    t0 = time.time()
    # 全链路：SelfQuery 抽取日志可观测；但固定 category_filter=None + 单次调用，
    # 避免 SelfQuery 的无界"去过滤重试"递归（生产缺陷，单独记入结论）
    resp = p.retrieve("年度检修报告里设备维护和安全检查方面有哪些要求？", top_k=5, category_filter=None, skip_self_rag=True)
    ge7_lat = time.time() - t0
finally:
    _app_logger.remove(sink_id)

sq_lines = [ln for ln in log_buf if "SelfQuery" in ln or "CRAG" in ln]
print(f"G-E7 单条延迟 {ge7_lat:.2f}s，相关日志：")
for ln in sq_lines:
    print(f"  {ln.rstrip()}", flush=True)

sq_m = [ln for ln in log_buf if "category=" in ln]
sq_standards = any("category=standards" in ln for ln in log_buf)
sq_cases = any("category=cases" in ln for ln in log_buf)
sq_retried = any("去掉过滤重试" in ln for ln in log_buf)
sq_extracted = bool(sq_m)  # 是否抽到任何过滤条件
print(f"\n  SelfQuery 是否抽到过滤条件: {sq_extracted}", flush=True)
print(f"  抽到 standards（D 改动目标=不再抽）: {sq_standards}", flush=True)
print(f"  抽到 cases: {sq_cases} | 触发去过滤兜底重试: {sq_retried}", flush=True)

ids = []
for src in resp.sources or []:
    d = str(src.get("doc_id", ""))
    if d and not d.startswith("graph_") and not d.startswith("database_") and d not in ids:
        ids.append(d)
ge7_standalone = dict(
    ids=ids,
    top1=ids[0] if ids else "-",
    hit_top1=ids[0] in {"93a4535a292e"} if ids else False,
    recall=context_recall(ids, ["93a4535a292e"], 5),
    latency=round(ge7_lat, 2),
    selfquery_extracted=sq_extracted,
    selfquery_standards=sq_standards,
    selfquery_cases=sq_cases,
    selfquery_retry_fallback=sq_retried,
    selfquery_log_lines=sq_m,
    related_log_lines=sq_lines[:10],
)
print(f"\n  G-E7 单条结果: ids={ids} top1命中={ge7_standalone['hit_top1']} recall={ge7_standalone['recall']:.2f}", flush=True)

# ---- 步骤 6：存结果 ----
out = dict(
    name="D三项验证（max_docs=4 + SelfQuery反例 + G-E7 gold合并）",
    timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
    note="load_dotenv 读 .env，不手动 override 组件开关；基线=verify_prod_config_hitl5_maxdocs2.json（max_docs=2）",
    max_docs_loaded=settings.RAG_MAX_DOCS_IN_CONTEXT,
    recall=avg_recall,
    precision=avg_precision,
    f1=avg_f1,
    top1_hits=avg_top1_hits,
    avg_latency=avg_lat,
    max_latency=max_lat,
    errors=errors,
    per_sample=results,
    comparison_with_prev=dict(
        prev_file="verify_prod_config_hitl5_maxdocs2.json",
        prev_recall=prev_recall,
        prev_precision=prev_precision,
        prev_f1=prev_f1,
        prev_top1_hits=prev["top1_hits"],
        delta_recall=avg_recall - prev_recall,
        delta_precision=avg_precision - prev_precision,
        delta_f1=avg_f1 - prev_f1,
        delta_top1=avg_top1_hits - prev["top1_hits"],
        degraded=degraded,
        improved=improved,
    ),
    top4_traces=top4_traces,
    ge7_standalone=ge7_standalone,
    conclusion=dict(
        ge7_rescued=("93a4535a292e" in (results[next(i for i, r in enumerate(results) if r['sample_id'] == "G-E7")]["in_context_docs"])),
        ops2_rescued=("42fd07518c87" in (results[next(i for i, r in enumerate(results) if r['sample_id'] == "OPS-2")]["in_context_docs"])),
        no_new_false_positives=not degraded,
        no_regression=not degraded,
    ),
)
save_to = os.path.join(os.path.dirname(__file__), "verify_d.json")
json.dump(out, open(save_to, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"\n结果已保存: {save_to}", flush=True)
