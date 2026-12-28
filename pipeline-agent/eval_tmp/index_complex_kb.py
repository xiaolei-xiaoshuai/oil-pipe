#!/usr/bin/env python3
"""把 eval_tmp/complex_kb（生产域 27 篇 .md 副本）索引进完全隔离的临时 collection。

隔离措施（正式库 pipeline_knowledge / t_kg_* / 社区与边 collection 全部不碰）：
  1. MILVUS_COLLECTION=pipeline_knowledge_eval_complex（环境变量，load_dotenv 不覆盖已设值）
  2. 社区/边 collection 换名：pipeline_knowledge_eval_complex_communities / _edges
  3. KnowledgeGraphBuilder.sync_to_database → no-op（保护生产 t_kg_node/t_kg_edge）
  4. 检索期 sync_sparse_index_if_needed → no-op（不向正式库重建 BM25）
  5. PIPELINE_KB_ROOT=eval_tmp/complex_kb：.registry（社区/边/图排序/文档图）与
     .feedback 一律落 eval 副本目录，不再按运行 cwd 覆写生产 knowledge_base/.registry
  6. seed：生产 document_graph.json 只读复制进 eval 副本 .registry（builder 图数据源
     与 12-25 评测一致；社区/边 JSON 由索引期生成、落 eval 副本）
注意：入库的是 eval_tmp/complex_kb 副本，生产 knowledge_base/ 目录与 .registry 零接触。
跑法：
  cd pipeline-agent && .venv/bin/python eval_tmp/index_complex_kb.py
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ① 必须在 import src 之前设置
os.environ["SKIP_STARTUP_WARMUP"] = "true"
os.environ["MILVUS_COLLECTION"] = "pipeline_knowledge_eval_complex"
os.environ["PIPELINE_KB_ROOT"] = str(ROOT / "eval_tmp" / "complex_kb")

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")  # override=False，不会覆盖上面已设的值

from src.config import settings

# 评测期固化开关（与消融脚本同款，避免入库 hook 干扰）
settings.RAG_LLM_EXTRACT = False
settings.RAG_DISTILL_EXPERT_GRAPH = False
settings.RAG_QUESTION_REFINE = False

# ② 临时社区/边 collection
from src.rag.community_vector_store import CommunityVectorStore
from src.rag.edge_collection import EdgeVectorStore

CommunityVectorStore.DEFAULT_COLLECTION = "pipeline_knowledge_eval_complex_communities"
EdgeVectorStore.DEFAULT_COLLECTION = "pipeline_knowledge_eval_complex_edges"

# ③ 图谱同步 MySQL → no-op
from src.knowledge_graph.builder import KnowledgeGraphBuilder

KnowledgeGraphBuilder.sync_to_database = lambda self, clear_existing=True: None

from src.rag.contextual_chunker import ContextualChunker
from src.rag.pipeline import RAGPipeline

KB = str(ROOT / "eval_tmp" / "complex_kb")

# ⑥ 图数据源 seed：builder 索引期读 PIPELINE_KB_ROOT/.registry/document_graph.json，
#    eval 副本没有该文件 → 图空 → 社区/边层全跳过（graph 配置退化）。
#    把生产 document_graph.json 只读复制进 eval 副本，图数据源与 2026-12-25 评测一致；
#    后续 build_communities / upsert_edge_vectors 把 communities.json / graph_edges.json
#    写进 eval 副本 .registry（生产零写入）。
import shutil

_EVAL_REG = ROOT / "eval_tmp" / "complex_kb" / ".registry"
_SRC_DOC_GRAPH = ROOT / "knowledge_base" / ".registry" / "document_graph.json"
_EVAL_REG.mkdir(parents=True, exist_ok=True)
shutil.copyfile(_SRC_DOC_GRAPH, _EVAL_REG / "document_graph.json")
print(f"[seed] document_graph.json → eval copy ({_SRC_DOC_GRAPH.stat().st_size / 1e6:.1f} MB)", flush=True)


def main() -> None:
    t0 = time.time()
    p = RAGPipeline(
        chunker=ContextualChunker(chunk_size=512, chunk_overlap=50, use_contextual=False, use_hype=False)
    )
    print(f"[init] collection={p.vector_store.collection_name} ({time.time()-t0:.1f}s)", flush=True)

    # bge-small-zh-v1.5 实际 512 维，HybridEmbeddings 硬编码 384 会让 Milvus 行数错乱
    dim = p.embeddings.dense_embeddings._model.get_sentence_embedding_dimension()
    if dim != p.embeddings.dimension:
        print(f"[fix] embedding dimension {p.embeddings.dimension} → {dim}", flush=True)
        p.embeddings.dimension = dim

    report = p.index_documents_report(KB, recreate=True)
    print(
        f"[index] docs={report.documents_indexed} chunks={report.chunk_count} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # ④ BM25 就绪 + 冻结
    n = p.ensure_retriever_ready(KB)
    p.sync_sparse_index_if_needed = lambda *a, **k: n
    print(f"[sparse] BM25 chunks={n}", flush=True)

    stats = p.vector_store.get_stats()
    print(f"[stats] {json.dumps(stats, ensure_ascii=False, default=str)[:300]}", flush=True)

    # 冒烟：用 golden set 前两条各检索一次，核对 doc_id 映射是否命中
    gold = json.load(open(ROOT / "eval_tmp" / "golden_set_complex.json", encoding="utf-8"))["samples"]
    for s in gold[:2]:
        resp = p.retrieve(s["query"], top_k=5, skip_self_rag=True)
        ids = [str(src.get("doc_id", "")) for src in (resp.sources or [])]
        hits = set(ids) & set(s["gold_docs"])
        print(f"[smoke] {s['id']} gold_hit={len(hits)}/{len(s['gold_docs'])} top5={ids}", flush=True)
    print(f"DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
