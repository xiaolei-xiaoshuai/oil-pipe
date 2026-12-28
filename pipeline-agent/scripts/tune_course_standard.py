"""按课程 L2-15 达标线扫描 RERANKER_THRESHOLD × top_k。

对 14 条单跳（doc_id recall/precision/F1）与 6 条超复杂（核心/要点/真实 precision）
分别统计，找 recall ≥0.8 且 precision ≥0.7 的生产甜点。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(HERE.parent / ".env")

from src.config import settings  # noqa: E402
from src.rag import get_rag_pipeline  # noqa: E402
from src.rag.reranker import Reranker  # noqa: E402
from scripts.eval_complex_answer_points import POINTS, coverage  # noqa: E402

SINGLE = json.loads((HERE / "golden_set_curated.json").read_text(encoding="utf-8"))["samples"]
COMPLEX = json.loads((HERE / "stress_complex_queries_fair.json").read_text(encoding="utf-8"))["cases"]
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
TOPS = [3, 4, 5]


def main() -> None:
    p = get_rag_pipeline()
    print("加载 BM25:", p.ensure_retriever_ready())
    # 预取候选，避免同一 query 重复检索
    single_cands = [p.retriever.retrieve(s["query"], top_k=15) for s in SINGLE]
    complex_cands = [p.retriever.retrieve(c["case"]["query"], top_k=15) for c in COMPLEX]
    rows = []
    t0 = time.perf_counter()
    for th in THRESHOLDS:
        rr = Reranker(threshold=th)
        for k in TOPS:
            # 14 条单跳
            recs, pres = [], []
            for s, cands in zip(SINGLE, single_cands):
                ranked = rr.rerank(s["query"], cands, top_k=k)
                ids = []
                for x in ranked:
                    d = str(x.doc_id)
                    if d not in ids:
                        ids.append(d)
                gold = set(s["gold_docs"])
                hit = len(gold & set(ids[:k]))
                recs.append(hit / len(gold))
                pres.append(hit / k if k else 0)
            rec, pre = sum(recs) / len(recs), sum(pres) / len(pres)
            f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0

            # 6 条超复杂
            cres, cpre, ccore, cpts = [], [], [], []
            for c, cands in zip(COMPLEX, complex_cands):
                q = c["case"]["query"]
                ranked = rr.rerank(q, cands, top_k=k)
                ids = []
                for x in ranked:
                    d = str(x.doc_id)
                    if d not in ids:
                        ids.append(d)
                gold, core = set(c["case"]["gold"]), set(c["case"]["core"])
                hit = len(gold & set(ids[:k]))
                cres.append(hit / len(gold))
                cpre.append(hit / k)
                ccore.append(len(core & set(ids[:k])) / len(core))
                text = "\n".join(x.full_text or x.content for x in ranked[:k])
                phit, _ = coverage(text, POINTS[c["case"]["id"]])
                cpts.append(phit / len(POINTS[c["case"]["id"]]))

            row = {
                "threshold": th, "top_k": k,
                "single_recall": round(rec, 3), "single_precision": round(pre, 3), "single_f1": round(f1, 3),
                "complex_core": round(sum(ccore) / len(ccore), 3),
                "complex_gold_recall": round(sum(cres) / len(cres), 3),
                "complex_precision": round(sum(cpre) / len(cpre), 3),
                "complex_points": round(sum(cpts) / len(cpts), 3),
            }
            rows.append(row)
            print(
                f"th={th:.1f} k={k} | 单跳 R={rec:.3f} P={pre:.3f} F1={f1:.3f}"
                f" | 复杂 核心={row['complex_core']:.3f} goldR={row['complex_gold_recall']:.3f}"
                f" P={row['complex_precision']:.3f} 要点={row['complex_points']:.3f}"
            )
    out = HERE / "tune_course_standard.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"用时 {time.perf_counter() - t0:.1f}s，saved: {out}")


if __name__ == "__main__":
    main()
