#!/usr/bin/env python3
"""逐组件消融测试：单独开关每个 RAG 增强组件，观察召回/精度/延迟/异常。

全程本地 Gemma 4（oMLX 8199）+ 本地 bge 向量模型 + Milvus Lite。
组件：
  baseline        全关（仅混合召回 + rerank + CRAG）
  multi_query     B1 多路查询扩展
  decompose       B1+B2 问题分解
  hyde            B3 假想答案检索
  graph           Graph RAG（社区摘要 + 边向量因果）
  combined        全部组件组合（真实场景）
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["SKIP_STARTUP_WARMUP"] = "true"
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from src.config import settings

# 评测期间固化：关闭入库 hook，避免启动重分块；保留组件开关由脚本控制
settings.RAG_LLM_EXTRACT = False
settings.RAG_DISTILL_EXPERT_GRAPH = False
settings.RAG_QUESTION_REFINE = False
settings.RAG_SELF_QUERY = False          # 消融时不引入过滤干扰（单独测 SelfQuery 才有意义）
settings.RAG_CONTEXT_COMPRESS = False    # 消融时不引入压缩干扰
settings.RAG_MAX_DOCS_IN_CONTEXT = 5     # 消融时不截断，观察各组件原始召回

from src.rag.contextual_chunker import ContextualChunker
from src.rag.pipeline import RAGPipeline

p = RAGPipeline(
    chunker=ContextualChunker(chunk_size=512, chunk_overlap=50, use_contextual=False, use_hype=False)
)
p.ensure_retriever_ready()

sys.path.insert(0, os.path.dirname(__file__))
from eval_ragas_metrics import context_recall, context_precision

samples = json.load(open(os.path.join(os.path.dirname(__file__), "golden_set_curated.json"), encoding="utf-8"))["samples"]

# 组件配置矩阵（只改组件开关，其他保持一致）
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


def run(name, cfg, limit=14):
    apply(cfg)
    rs, ps, lat, errors = [], [], [], 0
    for s in samples[:limit]:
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
        except Exception as exc:  # noqa: BLE001
            errors += 1
            print(f"  [{name}] {s['id']} ERROR: {exc}", flush=True)
        lat.append(time.time() - t0)
    recall = sum(rs) / len(rs) if rs else 0
    precision = sum(ps) / len(ps) if ps else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    print(
        f"{name:>12} | recall={recall:.3f} precision={precision:.3f} F1={f1:.3f} "
        f"| avg={sum(lat)/len(lat):.2f}s max={max(lat):.2f}s | errors={errors}",
        flush=True,
    )
    return dict(name=name, recall=recall, precision=precision, f1=f1,
                avg_latency=sum(lat)/len(lat), max_latency=max(lat), errors=errors)


if __name__ == "__main__":
    limit = int(os.environ.get("ABLATION_LIMIT", "14"))
    print(f"消融测试开始：{limit} 条样本，本地 Gemma 4 + bge + Milvus Lite", flush=True)
    print(f"{'config':>12} | 检索指标                | 延迟              | 异常", flush=True)
    results = []
    for name, cfg in CONFIGS.items():
        results.append(run(name, cfg, limit))
    out = os.path.join(os.path.dirname(__file__), "ablation_results.json")
    json.dump(results, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"结果已保存: {out}", flush=True)
