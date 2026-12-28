#!/usr/bin/env python3
"""词汇鸿沟查询对比：口语化查询在 baseline / multi_query / hyde 下的召回表现。

验证假设：扩展组件（B1 多路 / B3 HyDE）是为"召回不足"场景设计的。
现有 14 条评测问题都是"实体命中型"（单路 top-2 就命中），扩展组件零边际召回。
本脚本用"口语化、去领域术语"的查询制造词汇鸿沟，看扩展组件能否补召回。

跑法：
  .venv/bin/python scripts/eval_lexical_gap.py --dry-run    # 只打印查询集
  .venv/bin/python scripts/eval_lexical_gap.py --run        # 真跑（需 Gemma 4 + Milvus）
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(__file__))
from eval_ragas_metrics import context_recall, context_precision

import argparse

DEFAULT_DRY_RUN = True  # 默认 dry-run，避免误抢 Gemma


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", default=DEFAULT_DRY_RUN,
                        help="只打印查询集，不跑 pipeline（默认）")
    parser.add_argument("--run", dest="dry_run", action="store_false",
                        help="真跑 pipeline（需 Gemma 4 + Milvus）")
    args = parser.parse_args()

    qfile = os.path.join(os.path.dirname(__file__), "lexical_gap_queries.json")
    samples = json.load(open(qfile, encoding="utf-8"))["samples"]

    print(f"词汇鸿沟查询集（{len(samples)} 条）：")
    for s in samples:
        print(f"  {s['id']:<6} gold={s['gold_docs']}  | {s['query'][:40]}")

    if args.dry_run:
        print("\n[dry-run] 未跑 pipeline。加 --run 真跑（需 Gemma 4 8199 + Milvus 19530 都活）。")
        return

    # 真跑：初始化 pipeline（与消融脚本一致）
    os.environ["SKIP_STARTUP_WARMUP"] = "true"
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    from src.config import settings

    settings.RAG_LLM_EXTRACT = False
    settings.RAG_DISTILL_EXPERT_GRAPH = False
    settings.RAG_QUESTION_REFINE = False
    settings.RAG_SELF_QUERY = False
    settings.RAG_CONTEXT_COMPRESS = False
    settings.RAG_MAX_DOCS_IN_CONTEXT = 5

    from src.rag.contextual_chunker import ContextualChunker
    from src.rag.pipeline import RAGPipeline

    p = RAGPipeline(
        chunker=ContextualChunker(chunk_size=512, chunk_overlap=50, use_contextual=False, use_hype=False)
    )
    p.ensure_retriever_ready()

    CONFIGS = {
        "baseline": dict(multi_query=False, decompose=False, hyde=False),
        "multi_query": dict(multi_query=True, decompose=False, hyde=False),
        "hyde": dict(multi_query=False, decompose=False, hyde=True),
    }

    def apply(cfg):
        settings.RAG_MULTI_QUERY = cfg["multi_query"]
        settings.RAG_DECOMPOSE = cfg["decompose"]
        settings.RAG_HYDE = cfg["hyde"]
        settings.RAG_GRAPH_COMMUNITY = False
        settings.RAG_GRAPH_EDGE_VECTORS = False

    def top5(resp):
        ids = []
        for src in resp.sources or []:
            d = str(src.get("doc_id", ""))
            if d and not d.startswith("graph_") and d not in ids:
                ids.append(d)
        return ids[:5]

    print(f"\n{'='*70}\n开始跑 pipeline（{len(samples)} 条 × {len(CONFIGS)} 配置）\n{'='*70}")
    results = []
    for s in samples:
        row = {"id": s["id"], "query": s["query"], "gold_docs": s["gold_docs"], "configs": {}}
        for name, cfg in CONFIGS.items():
            apply(cfg)
            t0 = time.time()
            try:
                resp = p.retrieve(s["query"], top_k=5, skip_self_rag=True)
                seq = top5(resp)
                gold = set(s["gold_docs"])
                gold_rank = next((i for i, d in enumerate(seq) if d in gold), None)
                hit = gold_rank is not None
                row["configs"][name] = {
                    "recall": context_recall(seq, s["gold_docs"], 5),
                    "precision": context_precision(seq, s["gold_docs"], 5),
                    "gold_rank": gold_rank,
                    "hit": hit,
                    "top5": seq,
                    "latency": round(time.time() - t0, 2),
                }
                mark = "HIT" if hit else "MISS"
                print(f"  {s['id']:<6} [{name:>12}] {mark} gold_rank={gold_rank} "
                      f"recall={row['configs'][name]['recall']:.2f} "
                      f"precision={row['configs'][name]['precision']:.2f} "
                      f"({row['configs'][name]['latency']}s)")
            except Exception as exc:  # noqa: BLE001
                row["configs"][name] = {"error": str(exc)}
                print(f"  {s['id']:<6} [{name:>12}] ERROR: {exc}")
        results.append(row)

    # 汇总
    print(f"\n{'='*70}\n汇总（每条 query 的 3 配置平均）\n{'='*70}")
    for name in CONFIGS:
        recalls = [r["configs"][name]["recall"] for r in results if "recall" in r["configs"][name]]
        precisions = [r["configs"][name]["precision"] for r in results if "precision" in r["configs"][name]]
        hits = sum(1 for r in results if r["configs"].get(name, {}).get("hit"))
        avg_lat = sum(r["configs"][name].get("latency", 0) for r in results if "latency" in r["configs"][name]) / max(1, len(recalls))
        avg_r = sum(recalls) / len(recalls) if recalls else 0
        avg_p = sum(precisions) / len(precisions) if precisions else 0
        print(f"  {name:>12} | hits={hits}/{len(results)} avg_recall={avg_r:.3f} avg_precision={avg_p:.3f} avg_latency={avg_lat:.1f}s")

    out = os.path.join(os.path.dirname(__file__), "lexical_gap_results.json")
    json.dump(results, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {out}")


if __name__ == "__main__":
    main()
