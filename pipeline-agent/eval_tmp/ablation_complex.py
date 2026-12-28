#!/usr/bin/env python3
"""复合问题（生产管道域 40 条，每条横跨 2~3 篇文档）逐组件消融：6 配置 × 40 条。

目的：验证 CMRC 消融报告的结论根因——
  "multi_query/decompose 在单跳事实型分布里无收益，是否在复合问题分布下转正？"
关键观测点：
  - decompose 的 LLM 判定在复合题下是否 complex=True（CMRC 120/120 全判简单）
  - recall/Precision/F1/top1 六配置对比
  - 本次记录逐样本明细 + decompose 判定日志，便于定位缺陷
与 ablation_cmrc.py 同构，差异：
  - collection=pipeline_knowledge_eval_complex，golden set=golden_set_complex.json
  - graph 配置读 eval 副本目录的图（PIPELINE_KB_ROOT 指 eval_tmp/complex_kb，
    graph_rank 缓存 / .feedback / .registry 读写全部落 eval 副本，不碰生产目录）
跑法：
  cd pipeline-agent && .venv/bin/python eval_tmp/ablation_complex.py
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
os.environ["PIPELINE_KB_ROOT"] = str(ROOT / "eval_tmp" / "complex_kb")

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

# 幂等 seed：eval 副本 .registry 缺 document_graph.json 时从生产只读复制一份，
# 保证 RAGPipeline 构造器触发的 builder 单例（ensure_ready → build_from_data）
# 图数据源与 12-25 评测一致；社区/边 JSON 仍由 index_complex_kb.py 生成。
import shutil

_EVAL_REG = ROOT / "eval_tmp" / "complex_kb" / ".registry"
_SRC_DOC_GRAPH = ROOT / "knowledge_base" / ".registry" / "document_graph.json"
if not (_EVAL_REG / "document_graph.json").exists() and _SRC_DOC_GRAPH.exists():
    _EVAL_REG.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(_SRC_DOC_GRAPH, _EVAL_REG / "document_graph.json")
    print(f"[seed] document_graph.json → eval copy ({_SRC_DOC_GRAPH.stat().st_size / 1e6:.1f} MB)", flush=True)

from eval_ragas_metrics import context_precision, context_recall, f1_score

CONFIGS = {
    "baseline":   dict(multi_query=False, decompose=False, hyde=False, graph_community=False, graph_edge_vectors=False),
    "multi_query":dict(multi_query=True,  decompose=False, hyde=False, graph_community=False, graph_edge_vectors=False),
    "decompose":  dict(multi_query=True,  decompose=True,  hyde=False, graph_community=False, graph_edge_vectors=False),
    "hyde":       dict(multi_query=False, decompose=False, hyde=True,  graph_community=False, graph_edge_vectors=False),
    "graph":      dict(multi_query=False, decompose=False, hyde=False, graph_community=True,  graph_edge_vectors=True),
    "combined":   dict(multi_query=True,  decompose=True,  hyde=True,  graph_community=True,  graph_edge_vectors=True),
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

    # 兜底：确保 collection 已 load 进内存（索引脚本里出现过 not loaded 抖动）
    try:
        from pymilvus import Collection

        Collection("pipeline_knowledge_eval_complex").load()
        print("[init] collection load OK", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[init] collection load warn: {exc}", flush=True)
    print(f"[init] collection={p.vector_store.collection_name} BM25 chunks={n} samples={len(samples)}", flush=True)

    # decompose 判定记录器：包装 query_rewriter.decompose，记录 LLM 是否判 complex
    decompose_log = []

    def wrap_decompose():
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

    summary, all_rows = [], {}
    for name, cfg in CONFIGS.items():
        apply(cfg)
        decompose_log.clear()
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
            row["decompose_complex_judged"] = n_complex
            row["decompose_total"] = len(decompose_log)
        summary.append(row)
        all_rows[name] = rows
        print(
            f"{name:>12} | recall={row['recall']:.3f} precision={row['precision']:.3f} F1={row['f1']:.3f} "
            f"top1={row['top1_hit_rate']:.3f} | avg={row['avg_latency']:.2f}s max={row['max_latency']:.2f}s | err={errors}"
            + (f" | decompose判复杂 {n_complex}/{len(decompose_log)}" if cfg["decompose"] else ""),
            flush=True,
        )
        # 完全答不上的题（recall=0）单独列出
        zero = [r["id"] for r in rows if r["recall"] == 0]
        if zero:
            print(f"             recall=0: {zero}", flush=True)

    out = ROOT / "eval_tmp" / "ablation_complex_results.json"
    out.write_text(
        json.dumps(dict(summary=summary, rows=all_rows, decompose_log=decompose_log), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"结果已保存: {out}", flush=True)


if __name__ == "__main__":
    main()
