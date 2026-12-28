#!/usr/bin/env python3
"""临时第二知识库（CMRC 848 篇 / 120 题）逐组件消融：6 配置 × 120 条。

目的：回答 12 月消融报告遗留问题——
  "知识库扩大到数百篇、样本扩大到 120 条后，multi_query/decompose/HyDE 是否转正？"

与正式消融（scripts/ablation_components.py）同构，差异：
  - 指向临时 collection（隔离 guard 与 index_cmrc_kb.py 一致）
  - golden set = eval_tmp/golden_set_cmrc.json
  - graph 配置说明：临时库无 CMRC 文档图（LLM 抽取 hook 只挂 upload 路径），
    图层内容为静态管道域图 → 该配置实测"无关图层噪声影响"，非"图检索规模化收益"。
跑法：
  cd pipeline-agent && .venv/bin/python eval_tmp/ablation_cmrc.py
环境变量 ABLATION_LIMIT 控制样本数（默认 120）。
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
os.environ["MILVUS_COLLECTION"] = "pipeline_knowledge_eval_tmp"

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from src.config import settings

settings.RAG_LLM_EXTRACT = False
settings.RAG_DISTILL_EXPERT_GRAPH = False
settings.RAG_QUESTION_REFINE = False

from src.rag.community_vector_store import CommunityVectorStore
from src.rag.edge_collection import EdgeVectorStore

CommunityVectorStore.DEFAULT_COLLECTION = "pipeline_knowledge_eval_communities"
EdgeVectorStore.DEFAULT_COLLECTION = "pipeline_knowledge_eval_edges"

from src.knowledge_graph.builder import KnowledgeGraphBuilder

KnowledgeGraphBuilder.sync_to_database = lambda self, clear_existing=True: None

from src.rag.contextual_chunker import ContextualChunker
from src.rag.pipeline import RAGPipeline

KB = str(ROOT / "eval_tmp" / "cmrc_kb")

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
    limit = int(os.environ.get("ABLATION_LIMIT", "120"))
    samples = json.load(open(ROOT / "eval_tmp" / "golden_set_cmrc.json", encoding="utf-8"))["samples"][:limit]

    p = RAGPipeline(
        chunker=ContextualChunker(chunk_size=512, chunk_overlap=50, use_contextual=False, use_hype=False)
    )
    n = p.ensure_retriever_ready(KB)
    p.sync_sparse_index_if_needed = lambda *a, **k: n  # 冻结 BM25，检索期不再向正式库 sync
    print(f"[init] collection={p.vector_store.collection_name} BM25 chunks={n} samples={len(samples)}", flush=True)

    results = []
    for name, cfg in CONFIGS.items():
        apply(cfg)
        rs, ps, lat, errors, top1_hits = [], [], [], 0, 0
        for s in samples:
            t0 = time.time()
            try:
                resp = p.retrieve(s["query"], top_k=5, skip_self_rag=True)
                ids = []
                for src in resp.sources or []:
                    d = str(src.get("doc_id", ""))
                    if d and not d.startswith("graph_") and d not in ids:
                        ids.append(d)
                rs.append(context_recall(ids, s["gold_docs"], 5))
                ps.append(context_precision(ids, s["gold_docs"], 5))
                if ids and ids[0] in set(s["gold_docs"]):
                    top1_hits += 1
            except Exception as exc:  # noqa: BLE001
                errors += 1
                print(f"  [{name}] {s['id']} ERROR: {exc}", flush=True)
            lat.append(time.time() - t0)
        recall = sum(rs) / len(rs) if rs else 0
        precision = sum(ps) / len(ps) if ps else 0
        f1 = f1_score(precision, recall)
        row = dict(
            name=name, n=len(rs), recall=round(recall, 4), precision=round(precision, 4),
            f1=round(f1, 4), top1_hit_rate=round(top1_hits / max(len(rs), 1), 4),
            avg_latency=round(sum(lat) / len(lat), 2), max_latency=round(max(lat), 2), errors=errors,
        )
        results.append(row)
        print(
            f"{name:>12} | recall={row['recall']:.3f} precision={row['precision']:.3f} F1={row['f1']:.3f} "
            f"top1={row['top1_hit_rate']:.3f} | avg={row['avg_latency']:.2f}s max={row['max_latency']:.2f}s | err={errors}",
            flush=True,
        )

    out = ROOT / "eval_tmp" / "ablation_cmrc_results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已保存: {out}", flush=True)


if __name__ == "__main__":
    main()
