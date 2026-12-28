#!/usr/bin/env python3
"""两两组合消融：验证"为什么 combined 全家桶垫底"——剂量反应曲线。

背景（2026-12-25 复合问题消融）：
  - 单组件：graph 最优（F1 0.662）、decompose recall 最高但判定开关坏了（0/80 判复杂）
  - combined 全家桶垫底（F1 0.622、最慢 30.9s）
  - decompose 判定开关已修（_parse_json_object 剥 ```json 围栏），本轮 decompose 首次真正拆分

配置（8 个）：
  baseline    —— 锚点
  decompose   —— mq+dc 对（修复后真拆分）
  mq+hyde / mq+graph / dc+hyde / dc+graph / hyde+graph —— 两两组合
  combined    —— 全家桶（对照）

dc 组合注意：decompose 依赖 multi_query 路径（_build_multi_query_list），
故 dc+X 实为 mq+dc+X，与既有配置口径一致。
跑法：cd pipeline-agent && .venv/bin/python eval_tmp/ablation_pairs.py
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

os.environ["SKIP_STARTUP_WARMUP"] = "true"
os.environ["MILVUS_COLLECTION"] = "pipeline_knowledge_eval_complex"

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from src.config import settings

settings.RAG_LLM_EXTRACT = False
settings.RAG_DISTILL_EXPERT_GRAPH = False
settings.RAG_QUESTION_REFINE = False

from src.rag.community_vector_store import CommunityVectorStore
from src.rag.edge_collection import EdgeVectorStore

CommunityVectorStore.DEFAULT_COLLECTION = "pipeline_knowledge_eval_complex_communities"
EdgeVectorStore.DEFAULT_COLLECTION = "pipeline_knowledge_eval_complex_edges"

from src.knowledge_graph.builder import KnowledgeGraphBuilder

KnowledgeGraphBuilder.sync_to_database = lambda self, clear_existing=True: None

from src.rag.contextual_chunker import ContextualChunker
from src.rag.pipeline import RAGPipeline

KB = str(ROOT / "eval_tmp" / "complex_kb")

from eval_ragas_metrics import context_precision, context_recall, f1_score

CONFIGS = {
    "baseline":  dict(multi_query=False, decompose=False, hyde=False, graph_community=False, graph_edge_vectors=False),
    "decompose": dict(multi_query=True,  decompose=True,  hyde=False, graph_community=False, graph_edge_vectors=False),
    "mq+hyde":   dict(multi_query=True,  decompose=False, hyde=True,  graph_community=False, graph_edge_vectors=False),
    "mq+graph":  dict(multi_query=True,  decompose=False, hyde=False, graph_community=True,  graph_edge_vectors=True),
    "dc+hyde":   dict(multi_query=True,  decompose=True,  hyde=True,  graph_community=False, graph_edge_vectors=False),
    "dc+graph":  dict(multi_query=True,  decompose=True,  hyde=False, graph_community=True,  graph_edge_vectors=True),
    "hyde+graph": dict(multi_query=False, decompose=False, hyde=True, graph_community=True,  graph_edge_vectors=True),
    "combined":  dict(multi_query=True,  decompose=True,  hyde=True,  graph_community=True,  graph_edge_vectors=True),
}


def apply(cfg):
    settings.RAG_MULTI_QUERY = cfg["multi_query"]
    settings.RAG_DECOMPOSE = cfg["decompose"]
    settings.RAG_HYDE = cfg["hyde"]
    settings.RAG_GRAPH_COMMUNITY = cfg["graph_community"]
    settings.RAG_GRAPH_EDGE_VECTORS = cfg["graph_edge_vectors"]


def main() -> None:
    samples = json.load(open(ROOT / "eval_tmp" / "golden_set_complex.json", encoding="utf-8"))["samples"]

    p = RAGPipeline(
        chunker=ContextualChunker(chunk_size=512, chunk_overlap=50, use_contextual=False, use_hype=False)
    )
    n = p.ensure_retriever_ready(KB)
    p.sync_sparse_index_if_needed = lambda *a, **k: n  # 冻结 BM25

    # 兜底：确保 collection 已 load（index 脚本 recreate 后无人调 load，dense 会 not loaded）
    try:
        from pymilvus import Collection, connections

        connections.connect(host=os.getenv("MILVUS_HOST", "localhost"), port=os.getenv("MILVUS_PORT", "19530"))
        Collection("pipeline_knowledge_eval_complex").load()
        print("[init] collection load OK", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[init] collection load warn: {exc}", flush=True)
    print(f"[init] collection={p.vector_store.collection_name} BM25 chunks={n} samples={len(samples)}", flush=True)

    # decompose 判定记录器
    decompose_log = []
    _wrapped = {"on": False}

    def wrap_decompose():
        if _wrapped["on"]:
            return
        orig = p.query_rewriter.decompose

        def wrapped(query):
            try:
                r = orig(query)
                decompose_log.append(dict(q=query[:50], complex_=bool(r.get("complex")), conf=r.get("confidence"), n_subs=len(r.get("sub_queries") or [])))
            except Exception as exc:  # noqa: BLE001
                decompose_log.append(dict(q=query[:50], error=str(exc)))
                raise
            return r

        p.query_rewriter.decompose = wrapped
        _wrapped["on"] = True

    summary, all_rows, dc_snapshots = [], {}, {}
    for name, cfg in CONFIGS.items():
        apply(cfg)
        decompose_log.clear()
        _wrapped["on"] = False
        if cfg["decompose"]:
            wrap_decompose()
        rs, ps, lat, errors, top1_hits, rows = [], [], [], 0, 0, []
        for s in samples:
            t0 = time.time()
            try:
                resp = p.retrieve(s["query"], top_k=5, skip_self_rag=True)
                ids = []
                for src in resp.sources or []:
                    d = str(src.get("doc_id", ""))
                    if d and not d.startswith("graph_") and d not in ids:
                        ids.append(d)
                r = context_recall(ids, s["gold_docs"], 5)
                pr = context_precision(ids, s["gold_docs"], 5)
                rs.append(r)
                ps.append(pr)
                top1 = bool(ids and ids[0] in set(s["gold_docs"]))
                top1_hits += top1
                rows.append(dict(id=s["id"], type=s["type"], recall=round(r, 3), precision=round(pr, 3), top1=top1, n_hit=len(set(ids) & set(s["gold_docs"])), n_gold=len(s["gold_docs"]), latency=round(time.time() - t0, 2)))
            except Exception as exc:  # noqa: BLE001
                errors += 1
                print(f"  [{name}] {s['id']} ERROR: {exc}", flush=True)
            lat.append(time.time() - t0)
        recall = sum(rs) / len(rs) if rs else 0
        precision = sum(ps) / len(ps) if ps else 0
        row = dict(
            name=name, n=len(rs), recall=round(recall, 4), precision=round(precision, 4),
            f1=round(f1_score(precision, recall), 4),
            top1_hit_rate=round(top1_hits / max(len(rs), 1), 4),
            avg_latency=round(sum(lat) / len(lat), 2), max_latency=round(max(lat), 2), errors=errors,
        )
        if cfg["decompose"]:
            n_complex = sum(1 for e in decompose_log if e.get("complex_"))
            avg_subs = (sum(e.get("n_subs", 0) for e in decompose_log if e.get("complex_")) / n_complex) if n_complex else 0
            row["decompose_complex_judged"] = n_complex
            row["decompose_total"] = len(decompose_log)
            row["avg_sub_queries"] = round(avg_subs, 2)
            dc_snapshots[name] = list(decompose_log)
        summary.append(row)
        all_rows[name] = rows
        print(
            f"{name:>12} | recall={row['recall']:.3f} precision={row['precision']:.3f} F1={row['f1']:.3f} "
            f"top1={row['top1_hit_rate']:.3f} | avg={row['avg_latency']:.2f}s max={row['max_latency']:.2f}s | err={errors}"
            + (f" | 判复杂 {n_complex}/{len(decompose_log)} 均值子问题 {row['avg_sub_queries']}" if cfg["decompose"] else ""),
            flush=True,
        )
        zero = [r["id"] for r in rows if r["recall"] == 0]
        if zero:
            print(f"             recall=0: {zero}", flush=True)

    out = ROOT / "eval_tmp" / "ablation_pairs_results.json"
    out.write_text(
        json.dumps(dict(summary=summary, rows=all_rows, decompose_log=dc_snapshots), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"结果已保存: {out}", flush=True)


if __name__ == "__main__":
    main()
