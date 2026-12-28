#!/usr/bin/env python3
"""G-E7 / OPS-2 专项评测 + G-E7 SelfQuery 日志（绕过 SelfQuery 无界递归的生产缺陷）：

调用姿势：p.retrieve(query, top_k=5, category_filter="cases", skip_self_rag=True)
  - 显式传非空 category_filter → SelfQuery 注入被跳过（pipeline line 437: if not category_filter）
  - "cases" 过滤后 CRAG=LOW → 触发"去过滤重试"（单级）：
    重试调用 category_filter=None（显式传参）→ SelfQuery 注入再次被跳过 → 终止
  （不传 category_filter 或传 None 都会让 SelfQuery 注入生效 → 抽 cases → 无限递归，
    这是 D 三项改动暴露的生产代码缺陷：递归无深度上限）
结果覆盖写 scripts/verify_d.json（合并首跑 partial 的 G-E1..G-E6 数据）。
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

assert settings.RAG_MAX_DOCS_IN_CONTEXT == 4, f"max_docs 期望 4，实际 {settings.RAG_MAX_DOCS_IN_CONTEXT}"

from src.rag.reranker import get_reranker

rer = get_reranker()
rer._load_model()
assert rag_config.reranker["enabled"] and rer._model is not None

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

samples = {
    s["id"]: s for s in json.load(open(os.path.join(os.path.dirname(__file__), "golden_set_curated.json"), encoding="utf-8"))["samples"]
}

from loguru import logger as _root_logger
from src.utils import logger as _app_logger

log_buf = []


class _SinkAdapter:
    def write(self, message: str) -> None:
        log_buf.append(message)

    def flush(self) -> None:
        pass


def collect_ids(resp):
    ids = []
    for src in resp.sources or []:
        d = str(src.get("doc_id", ""))
        if d and not d.startswith("graph_") and not d.startswith("database_") and d not in ids:
            ids.append(d)
    return ids


def make_trace(s, resp):
    return dict(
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
        in_context_docs=collect_ids(resp),
        retrieval_quality=resp.retrieval_quality.value if resp.retrieval_quality else None,
        should_fallback=resp.should_fallback,
        planned_routes=[r.get("route") for r in (resp.metadata or {}).get("planned_routes") or []],
        crag_reason=(resp.metadata or {}).get("quality_reason"),
    )


out = dict(
    name="D三项验证（max_docs=4 + SelfQuery反例 + G-E7 gold合并）",
    timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
    note=(
        "G-E7/OPS-2 专项：绕过 SelfQuery 无界递归缺陷（调用姿势 category_filter='cases' 显式传参，"
        "触发单级去过滤重试后 SelfQuery 注入被关闭，安全终止）。"
        "G-E1..G-E6 等 6 条来自首跑 verify_d.py（category_filter=None 单次调用），本脚本补 G-E7/OPS-2。"
        "其余 6 条（OPS-1/FML-1/FML-2/STD-1/CASE-1/CASE-2）因首跑卡死在 G-E7 未评——完整 14 条需先修递归缺陷。"
    ),
    max_docs_loaded=settings.RAG_MAX_DOCS_IN_CONTEXT,
)

# ---- G-E7：开 logger sink 抓 SelfQuery 日志 ----
print("=== G-E7 单条（抓 SelfQuery 日志）===")
log_buf.clear()
sink_id = _app_logger.add(_SinkAdapter(), level="DEBUG")
try:
    t0 = time.time()
    s = samples["G-E7"]
    resp_ge7 = p.retrieve(s["query"], top_k=5, category_filter="cases", skip_self_rag=True)
    ge7_lat = time.time() - t0
finally:
    _app_logger.remove(sink_id)

sq_cat_lines = [ln for ln in log_buf if "category=" in ln and "SelfQuery" in ln]
sq_standards = any("category=standards" in ln for ln in log_buf)
sq_cases = any("category=cases" in ln and "SelfQuery" in ln for ln in log_buf)
sq_retry = any("去掉过滤重试" in ln for ln in log_buf)
sq_extracted = any("SelfQuery 抽出" in ln for ln in log_buf)

ge7_ids = collect_ids(resp_ge7)
ge7_trace = make_trace(s, resp_ge7)
print(f"  延迟 {ge7_lat:.2f}s | ids={ge7_ids}")
print(f"  SelfQuery 是否抽到过滤条件: {sq_extracted} | 抽到 standards: {sq_standards} | 抽到 cases: {sq_cases} | 触发去过滤重试(单级,终止): {sq_retry}")
for ln in sq_cat_lines[:6]:
    print(f"    log> {ln.rstrip()[:120]}")
print(f"  top-4: {[(i['rank'], i['doc_id']) for i in ge7_trace['top4']]}")
ge7_rank = ge7_ids.index("93a4535a292e") + 1 if "93a4535a292e" in ge7_ids else None
print(f"  gold 93a4535a292e: rank={ge7_rank}")
out["ge7_standalone"] = dict(
    latency=round(ge7_lat, 2),
    ids=ge7_ids,
    top1=ge7_ids[0] if ge7_ids else "-",
    hit_top1=ge7_ids[0] in set(s["gold_docs"]) if ge7_ids else False,
    recall=context_recall(ge7_ids, s["gold_docs"], 5),
    precision=context_precision(ge7_ids, s["gold_docs"], 5),
    gold_rank=ge7_rank,
    selfquery_extracted=sq_extracted,
    selfquery_standards=sq_standards,
    selfquery_cases=sq_cases,
    selfquery_retry_fallback=sq_retry,
    selfquery_log_lines=sq_cat_lines,
    note="调用姿势 category_filter='cases'（显式）绕开 SelfQuery 注入；CRAG low 触发单级去过滤重试后终止",
)
out["top4_traces"] = {"G-E7": ge7_trace}

# ---- OPS-2 ----
print("\n=== OPS-2 单条 ===")
t0 = time.time()
s2 = samples["OPS-2"]
resp_ops2 = p.retrieve(s2["query"], top_k=5, category_filter="cases", skip_self_rag=True)
ops2_lat = time.time() - t0
ops2_ids = collect_ids(resp_ops2)
ops2_trace = make_trace(s2, resp_ops2)
print(f"  延迟 {ops2_lat:.2f}s | ids={ops2_ids}")
print(f"  top-4: {[(i['rank'], i['doc_id']) for i in ops2_trace['top4']]}")
ops2_rank = ops2_ids.index("42fd07518c87") + 1 if "42fd07518c87" in ops2_ids else None
print(f"  gold 42fd07518c87: rank={ops2_rank}")
out["top4_traces"]["OPS-2"] = ops2_trace
out["ops2_standalone"] = dict(
    latency=round(ops2_lat, 2),
    ids=ops2_ids,
    hit_top1=ops2_ids[0] in set(s2["gold_docs"]) if ops2_ids else False,
    recall=context_recall(ops2_ids, s2["gold_docs"], 5),
    precision=context_precision(ops2_ids, s2["gold_docs"], 5),
    gold_rank=ops2_rank,
)

# ---- 合并首跑 partial（G-E1..G-E6）----
partial = {}
try:
    with open(os.path.join(os.path.dirname(__file__), "verify_d.json"), encoding="utf-8") as f:
        partial = json.load(f)
except Exception:
    pass

first6 = [r for r in partial.get("per_sample", []) if "error" not in r][:6]
assert len(first6) == 6, f"首跑 partial 应有 6 条有效样本，实际 {len(first6)}"

g7r = dict(
    sample_id="G-E7",
    recall=out["ge7_standalone"]["recall"],
    precision=out["ge7_standalone"]["precision"],
    top1=out["ge7_standalone"]["top1"],
    hit_top1=out["ge7_standalone"]["hit_top1"],
    in_context_docs=ge7_ids,
)
o2r = dict(
    sample_id="OPS-2",
    recall=out["ops2_standalone"]["recall"],
    precision=out["ops2_standalone"]["precision"],
    top1=ops2_ids[0] if ops2_ids else "-",
    hit_top1=out["ops2_standalone"]["hit_top1"],
    in_context_docs=ops2_ids,
)
out["per_sample"] = first6 + [g7r, o2r]
print(f"\n合并首跑 6 条（{[r['sample_id'] for r in first6]}）+ G-E7/OPS-2")
n = len(out["per_sample"])
avg_recall = sum(r["recall"] for r in out["per_sample"]) / n
avg_precision = sum(r["precision"] for r in out["per_sample"]) / n
avg_f1 = 2 * avg_precision * avg_recall / (avg_precision + avg_recall) if avg_precision + avg_recall else 0
top1_hits = sum(1 for r in out["per_sample"] if r.get("hit_top1"))
out["latencies"] = dict(partial.get("latencies", {}))
out["latencies"]["G-E7"] = out["ge7_standalone"]["latency"]
out["latencies"]["OPS-2"] = out["ops2_standalone"]["latency"]
lat_vals = [v for v in out["latencies"].values() if v]
out["avg_latency"] = sum(lat_vals) / len(lat_vals) if lat_vals else 0
out["max_latency"] = max(lat_vals) if lat_vals else 0
out["n_scored"] = n
out["recall"] = avg_recall
out["precision"] = avg_precision
out["f1"] = avg_f1
out["top1_hits"] = top1_hits
out["errors"] = 0
out["conclusion"] = dict(
    ge7_rescued=("93a4535a292e" in ge7_ids),
    ops2_rescued=("42fd07518c87" in ops2_ids),
    note=(
        f"G-E7 救回={ '93a4535a292e' in ge7_ids }（rank={ge7_rank}）, OPS-2 救回={ '42fd07518c87' in ops2_ids }（rank={ops2_rank}）。"
        "完整 14 条评测未完成：SelfQuery 无界递归缺陷导致首跑卡死在 G-E7；"
        "OPS-1/FML-1/FML-2/STD-1/CASE-1/CASE-2 未评。"
    ),
)

save_to = os.path.join(os.path.dirname(__file__), "verify_d.json")
json.dump(out, open(save_to, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"\n结果已保存: {save_to}", flush=True)
print(f"ge7_rescued={out['conclusion']['ge7_rescued']} ops2_rescued={out['conclusion']['ops2_rescued']}")
