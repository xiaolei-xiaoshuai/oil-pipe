#!/usr/bin/env python3
"""把 eval_tmp/cmrc_kb（848 篇 CMRC 段落）索引进完全隔离的临时 Milvus collection。

隔离措施（正式库 pipeline_knowledge / t_kg_* / 社区与边 collection 全部不碰）：
  1. MILVUS_COLLECTION=pipeline_knowledge_eval_tmp（环境变量，load_dotenv 不覆盖已设值）
  2. 社区/边 collection 换名：pipeline_knowledge_eval_communities / _edges
  3. KnowledgeGraphBuilder.sync_to_database → no-op（否则会 DELETE 生产 t_kg_node/t_kg_edge）
  4. 检索期 sync_sparse_index_if_needed → no-op（否则会拿正式库重建 BM25）
跑法：
  cd pipeline-agent && .venv/bin/python eval_tmp/index_cmrc_kb.py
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
os.environ["MILVUS_COLLECTION"] = "pipeline_knowledge_eval_tmp"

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

CommunityVectorStore.DEFAULT_COLLECTION = "pipeline_knowledge_eval_communities"
EdgeVectorStore.DEFAULT_COLLECTION = "pipeline_knowledge_eval_edges"

# ③ 图谱同步 MySQL → no-op（保护生产 t_kg_node/t_kg_edge）
from src.knowledge_graph.builder import KnowledgeGraphBuilder

KnowledgeGraphBuilder.sync_to_database = lambda self, clear_existing=True: None

from src.rag.contextual_chunker import ContextualChunker
from src.rag.pipeline import RAGPipeline

KB = str(ROOT / "eval_tmp" / "cmrc_kb")


def main() -> None:
    t0 = time.time()
    p = RAGPipeline(
        chunker=ContextualChunker(chunk_size=512, chunk_overlap=50, use_contextual=False, use_hype=False)
    )
    print(f"[init] collection={p.vector_store.collection_name} ({time.time()-t0:.1f}s)", flush=True)

    # HybridEmbeddings 对 local 后端硬编码 dimension=384，但 bge-small-zh-v1.5 实际是
    # 512 维；schema 维度不符会让 Milvus 把字段 float 总数/dim 当行数（1191×512/384=1588）
    # 直接报 num_rows 不一致。这里按模型实际维度修正。
    dim = p.embeddings.dense_embeddings._model.get_sentence_embedding_dimension()
    if dim != p.embeddings.dimension:
        print(f"[fix] embedding dimension {p.embeddings.dimension} → {dim}", flush=True)
        p.embeddings.dimension = dim

    report = p.index_documents_report(KB, recreate=True)
    print(
        f"[index] docs={report.documents_indexed} chunks={report.chunk_count} "
        f"({time.time()-t0:.1f}s)",
        flush=True,
    )

    # ④ BM25 就绪 + 冻结（检索期不再 sync）
    n = p.ensure_retriever_ready(KB)
    p.sync_sparse_index_if_needed = lambda *a, **k: n
    print(f"[sparse] BM25 chunks={n}", flush=True)

    stats = p.vector_store.get_stats()
    print(f"[stats] {json.dumps(stats, ensure_ascii=False, default=str)[:300]}", flush=True)

    # 冒烟：抽 golden set 第一条检索一次
    gold = json.load(open(ROOT / "eval_tmp" / "golden_set_cmrc.json", encoding="utf-8"))["samples"]
    s = gold[0]
    resp = p.retrieve(s["query"], top_k=5, skip_self_rag=True)
    ids = [str(src.get("doc_id", "")) for src in (resp.sources or [])]
    hit = s["gold_docs"][0] in ids
    print(f"[smoke] q={s['query'][:30]} gold={s['gold_docs'][0]} top5={ids} hit={hit}", flush=True)
    print(f"DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
