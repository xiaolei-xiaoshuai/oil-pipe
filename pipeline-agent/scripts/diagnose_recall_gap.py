#!/usr/bin/env python3
"""G-E7 / OPS-2 召回层解剖诊断（只查不改）。

背景：生产配置（rerank 开、图 RAG 开、多路/分解/假想答案关、max_docs=2、HITL=5s）
14 条评测里 G-E7 和 OPS-2 两条 top-1 答偏，gold 文档不在 top-5。
本脚本对这两条问题做"召回层解剖"，定位漏检根因：

  1. BM25 词面排名：gold 在 BM25 top-20 的排名（单独跑 sparse 腿）
  2. Dense 向量排名：gold 在 dense top-20 的排名（单独跑 dense 腿）
  3. 混合 + rerank 排名：完整 pipeline（hybrid + rerank）gold 在 top-10 的排名
     → 区分"召回层漏"（hybrid 候选里就没有）还是"rerank 排序漏"（有但被压下去）
  4. 图 RAG 腿：graph 路是否触发、补了什么（edge/community 命中 + doc_id 对照）
  5. gold 标注核对：doc_id 对应的标题/文件/类型（registry 层面）
  6. 内容类型识别：gold 文档是文段/表格/公式型（为内容类型感知分块 C 项提供依据）

全程本地 Gemma 4 (8199) + bge 向量 + bge-reranker 本地缓存 + Milvus Lite (19530)。
不改任何生产代码，不改 .env。结果存 scripts/diagnose_recall_gap.json。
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
from src.rag.contextual_chunker import ContextualChunker
from src.rag.hybrid_retriever import get_retriever
from src.rag.pipeline import RAGPipeline
from src.rag.reranker import get_reranker

TOP20 = 20   # BM25 / dense 单腿观察窗口
TOP10 = 10   # 完整 pipeline 观察窗口

# 诊断目标（与 golden_set_curated.json 一致）
TARGETS = [
    {
        "id": "G-E7",
        "query": "年度检修报告里设备维护和安全检查方面有哪些要求？",
        "gold_docs": ["465e9dd71e50", "93a4535a292e"],
        "note_top1_from_eval": "c388140d9d07（管道工程标准与规范）",
    },
    {
        "id": "OPS-2",
        "query": "泵站出站压力偏低和流量不足分别可能是什么原因，怎么诊断处理？",
        "gold_docs": ["42fd07518c87"],
        "note_top1_from_eval": "7d79437de1c1（泵站出口压力低处置方案）",
    },
]

# 需要内容对比的 doc_id（OPS-2 gold vs top-2 候选 / G-E7 gold vs top-1）
COMPARE_DOC_IDS = [
    "7d79437de1c1",  # OPS-2 实际 top-2 搜到的"泵站出口压力低处置方案"
    "42fd07518c87",  # OPS-2 gold（管道系统故障诊断知识）
    "465e9dd71e50",  # G-E7 gold（某输油管道 2025 年度检修运行分析报告）
    "93a4535a292e",  # G-E7 gold（G-E7-年度检修报告 distilled）
    "c388140d9d07",  # G-E7 实际 top-1（管道工程标准与规范）
]


def load_registry_docs():
    """读 registry documents.json，返回 {doc_id: doc}。"""
    reg_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "knowledge_base", ".registry", "documents.json"))
    raw = json.load(open(reg_path, encoding="utf-8"))
    docs = raw if isinstance(raw, list) else raw.get("documents", raw)
    out = {}
    if isinstance(docs, dict):
        for k, v in docs.items():
            if isinstance(v, dict):
                out[str(v.get("doc_id", k))] = v
                out[str(k)] = v
    else:
        for d in docs:
            out[str(d.get("doc_id"))] = d
    return out


def rank_in_ids(ordered_doc_ids, target_ids):
    """target_ids 中每个在 ordered_doc_ids（按排名顺序）里的首次出现位置（1-based）。"""
    result = {}
    for t in target_ids:
        try:
            result[t] = ordered_doc_ids.index(t) + 1
        except ValueError:
            result[t] = None
    return result


def content_type_of(doc, text):
    """粗略识别文档内容类型：表格型 / 公式型 / 文段型。"""
    n_rows = len(re.findall(r"^\s*\|.*\|\s*$", text, re.MULTILINE))
    has_formula = bool(re.search(r"\\(frac|sum|int|sqrt|log|sin|cos)|\d+\s*\\times|f\s*\(\s*[^)]+\)", text))
    n_chars = len(text.strip())
    if n_rows >= 3:
        ctype = "表格型"
    elif has_formula:
        ctype = "公式型"
    else:
        ctype = "文段型"
    return {
        "category": doc.get("category"),
        "title": doc.get("title"),
        "file_name": doc.get("file_name"),
        "content_type": ctype,
        "table_rows": n_rows,
        "char_len": n_chars,
    }


def main():
    t_start = time.time()
    print("=== 召回层解剖诊断（G-E7 / OPS-2）===")
    print(f"settings.RAG_USE_RERANKING={settings.RAG_USE_RERANKING} "
          f"RAG_GRAPH_COMMUNITY={settings.RAG_GRAPH_COMMUNITY} "
          f"max_docs={settings.RAG_MAX_DOCS_IN_CONTEXT}")

    # 预加载 reranker，避免首条样本延迟
    rer = get_reranker()
    rer._load_model()
    print(f"reranker loaded: {type(rer).__name__} model_loaded={rer._model is not None}")

    reg_docs = load_registry_docs()

    # ---- 初始化完整 pipeline（含 hybrid 检索器 + graph 腿 + rerank）----
    p = RAGPipeline(
        chunker=ContextualChunker(
            chunk_size=rag_config.chunking["chunk_size"],
            chunk_overlap=rag_config.chunking["chunk_overlap"],
            use_contextual=False,
            use_hype=False,
        )
    )
    p.ensure_retriever_ready()
    retriever = p.retriever
    sparse_chunks = len(getattr(retriever, "_index_to_chunk", {}))
    print(f"sparse corpus chunks={sparse_chunks}")

    out = {
        "name": "diagnose_recall_gap",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "G-E7/OPS-2 召回层解剖：BM25/dense 单腿排名 + 完整 pipeline 排名 + graph 腿 + gold 标注核对 + 内容类型识别。只查不改。",
        "sparse_chunks": sparse_chunks,
        "per_target": {},
        "doc_comparison": {},
    }

    for target in TARGETS:
        qid, query, gold = target["id"], target["query"], target["gold_docs"]
        print(f"\n----- [{qid}] {query} -----")

        # ============ 腿 1：BM25 单腿 top-20 ============
        bm25_top = []
        for idx, score in retriever.embeddings.sparse_search(query, TOP20):
            chunk = retriever._index_to_chunk.get(idx, {})
            bm25_top.append({
                "doc_id": str(chunk.get("doc_id", "")),
                "doc_title": chunk.get("doc_title", ""),
                "score": round(float(score), 4),
                "preview": (chunk.get("content") or "")[:80],
            })
        bm25_doc_ids = [b["doc_id"] for b in bm25_top]
        gold_bm25 = rank_in_ids(bm25_doc_ids, gold)

        # ============ 腿 2：Dense 单腿 top-20 ============
        dense_raw = retriever._dense_search(query, TOP20, None)
        dense_top = []
        for r in dense_raw:
            dense_top.append({
                "doc_id": str(r.get("doc_id", "")),
                "doc_title": r.get("doc_title", ""),
                "score": round(float(r.get("score", 0.0)), 4),
                "preview": (r.get("content") or "")[:80],
            })
        dense_doc_ids = [d["doc_id"] for d in dense_top]
        gold_dense = rank_in_ids(dense_doc_ids, gold)

        # ============ 腿 3：完整 pipeline 分层解剖 ============
        # 3a. hybrid RRF 候选层（不走 rerank）：gold 是否在候选池里
        bundle = retriever.retrieve_debug_bundle(query=query, top_k=TOP10, use_hybrid=True)
        hybrid_raw = bundle["hybrid_raw_results"]
        hybrid_ids = [str(r.doc_id) for r in hybrid_raw]
        gold_hybrid = rank_in_ids(hybrid_ids, gold)

        # 3b. rerank 后层（只 rerank，与生产同参：候选 top20 → rerank → 按 doc_id 去重取 top10）
        t0 = time.time()
        hybrid_results = retriever.retrieve(query=query, top_k=20, use_hybrid=True)
        reranked = p.reranker.rerank(query=query, results=hybrid_results, top_k=20)
        reranked = p._dedupe_rerank_results(reranked)
        # 进一步按 doc_id 去重（一个 doc 的多个 chunk 只保留最高分 chunk），得到 doc 级 top10
        seen_docs, deduped = set(), []
        for r in sorted(reranked, key=lambda x: x.final_score, reverse=True):
            d = str(r.doc_id)
            if d in seen_docs:
                continue
            seen_docs.add(d)
            deduped.append(r)
        reranked = deduped
        rerank_lat = time.time() - t0
        rerank_ids = [str(r.doc_id) for r in reranked[:TOP10]]
        gold_rerank = rank_in_ids(rerank_ids, gold)

        # 3c. graph 腿直调（不依赖 pipeline 的 agentic 路由决策，纯看图腿命中）
        graph_batch = p.graph_rag.retrieve(query, top_k=3)
        graph_triggered = bool(graph_batch)
        graph_items = [
            {
                "type": g.get("type"),
                "preview": str(g.get("content", ""))[:120],
                "entities": g.get("entities"),
                "relations": [
                    {k: r.get(k) for k in ("source", "target", "type")}
                    for r in (g.get("relations") or [])
                ],
                "community_id": (g.get("community") or {}).get("community_id"),
            }
            for g in graph_batch
        ]

        print(f"  Hybrid(RRF) top10 gold排名={gold_hybrid}")
        for i, r in enumerate(hybrid_raw[:5], 1):
            print(f"    hybrid #{i:2d} {r.doc_id} {r.doc_title} (score={round(float(r.score),4)})")
        print(f"  Rerank top10 ids={rerank_ids} gold排名={gold_rerank}")
        print(f"  graph腿直调: triggered={graph_triggered} hits={len(graph_batch)}")
        for g in graph_batch:
            print(f"    graph[{g.get('type')}]: {str(g.get('content',''))[:100]}")

        out["per_target"][qid] = {
            "query": query,
            "gold_docs": gold,
            "note_top1_from_eval": target["note_top1_from_eval"],
            "bm25": {
                "top20_count": len(bm25_top),
                "gold_rank": gold_bm25,
                "top5": bm25_top[:5],
            },
            "dense": {
                "top20_count": len(dense_top),
                "gold_rank": gold_dense,
                "top5": dense_top[:5],
            },
            "pipeline": {
                "hybrid_rrf_top10_doc_ids": hybrid_ids,
                "hybrid_rrf_gold_rank": gold_hybrid,
                "rerank_top10_doc_ids": rerank_ids,
                "rerank_gold_rank": gold_rerank,
                "rerank_latency_sec": round(rerank_lat, 2),
                "graph_triggered": graph_triggered,
                "graph_items": graph_items[:6],
                "graph_hits": len(graph_batch),
            },
        }

        print(f"  BM25  top20={len(bm25_top)} gold排名={gold_bm25}")
        for b in bm25_top[:5]:
            print(f"    bm25 #{bm25_doc_ids.index(b['doc_id'])+1:2d} {b['doc_id']} {b['score']:.3f} {b['doc_title']}")
        print(f"  Dense top20={len(dense_top)} gold排名={gold_dense}")
        for d in dense_top[:5]:
            print(f"    dense #{dense_doc_ids.index(d['doc_id'])+1:2d} {d['doc_id']} {d['score']:.3f} {d['doc_title']}")

    # ============ gold 标注核对 + 内容类型识别 ============
    kb_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "knowledge_base"))

    for did in COMPARE_DOC_IDS:
        doc = reg_docs.get(did, {})
        fname = doc.get("file_name")
        ctype = None
        text = ""
        if fname:
            fpath = os.path.join(kb_root, doc.get("category", ""), fname) if os.path.isdir(os.path.join(kb_root, doc.get("category", ""))) else None
            if fpath is None or not os.path.exists(fpath):
                # 回退：在 knowledge_base 各子目录找
                for sub in os.listdir(kb_root):
                    cand = os.path.join(kb_root, sub, fname)
                    if os.path.exists(cand):
                        fpath = cand
                        break
            if fpath and os.path.exists(fpath):
                text = open(fpath, encoding="utf-8").read()
                ctype = content_type_of(doc, text)
                ctype["file_path"] = fpath
                ctype["first_300"] = text[:300]
        out["doc_comparison"][did] = {
            "doc_id": did,
            "title": doc.get("title"),
            "file_name": fname,
            "category": doc.get("category"),
            "source": doc.get("source"),
            "content_type": ctype,
        }
        print(f"\n[{did}] {doc.get('title')} | file={fname} cat={doc.get('category')} type={ctype and ctype['content_type']}")

    out["elapsed_sec"] = round(time.time() - t_start, 1)
    save_to = os.path.join(os.path.dirname(__file__), "diagnose_recall_gap.json")
    json.dump(out, open(save_to, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {save_to} (total {out['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
