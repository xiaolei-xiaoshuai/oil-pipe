"""超级复杂问题逐组件消融（5 组 × 6 题，双口径：核心手册命中 + 答案要点覆盖）。

in-process 直调 RAGPipeline.retrieve，与 eval_complex_answer_points.py
和 stress_complex_queries_fair.json 复用同一批题目、要点与 gold/core 标注。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

from src.rag import get_rag_pipeline  # noqa: E402
from scripts.eval_complex_answer_points import POINTS, coverage  # noqa: E402

FAIR = json.loads((HERE / "stress_complex_queries_fair.json").read_text(encoding="utf-8"))

BASE = {"rerank": True, "graph": True, "refine": True,
        "multi": False, "decompose": False, "hyde": False}
MODES = {
    "baseline(生产默认)": BASE,
    "decompose_only(单开问题分解)": {**BASE, "decompose": True},
    "multi_only(单开多路查询)": {**BASE, "multi": True},
    "recommended(模型推荐)": None,  # 每题按 fair 结果填写
    "all_on(全开增强)": {**BASE, "multi": True, "decompose": True, "hyde": True},
}
LABEL_TO_KEY = {
    "强重排": "rerank", "图 RAG": "graph", "在线补全（HITL）": "refine",
    "多路查询": "multi", "问题分解": "decompose", "HyDE 假想答案": "hyde",
}


def main() -> None:
    p = get_rag_pipeline()
    rows = []
    for c in FAIR["cases"]:
        cid = c["case"]["id"]
        q = c["case"]["query"]
        gold, core, pts = set(c["case"]["gold"]), set(c["case"]["core"]), POINTS[cid]
        rec_labels = c["modes"]["recommended"].get("options") or {}
        modes = dict(MODES)
        modes["recommended(模型推荐)"] = {
            **BASE, **{LABEL_TO_KEY[k]: v for k, v in rec_labels.items() if k in LABEL_TO_KEY}
        }
        row = {"id": cid, "name": c["case"]["name"], "gold": len(gold), "core": len(core), "points": len(pts), "modes": {}}
        print(f"\n=== {cid} {c['case']['name']} ===")
        for mode, opts in modes.items():
            t0 = time.perf_counter()
            r = p.retrieve(q, top_k=5, retrieval_options=opts)
            dt = round(time.perf_counter() - t0, 2)
            real = [x.get("doc_id") for x in r.sources if not str(x.get("doc_id", "")).startswith(("graph_", "database_"))]
            ch = len(core & set(real))
            gh = len(gold & set(real))
            prec = gh / len(real) if real else 0.0
            phit, _ = coverage(r.context, pts)
            row["modes"][mode] = {
                "core_hit": ch, "gold_hit": gh, "real_precision": round(prec, 3),
                "point_hit": phit, "latency": dt,
            }
            print(f"  {mode:28s} | 核心 {ch}/{len(core)} | gold {gh}/{len(gold)} | 要点 {phit}/{len(pts)} | {dt:5.2f}s")
        rows.append(row)

    summary = {}
    for mode in MODES:
        rs = [r["modes"][mode] for r in rows]
        n = len(rs)
        summary[mode] = {
            "core_rate": round(sum(x["core_hit"] / r["core"] for x, r in zip(rs, rows)) / n, 3),
            "gold_recall": round(sum(x["gold_hit"] / r["gold"] for x, r in zip(rs, rows)) / n, 3),
            "real_precision": round(sum(x["real_precision"] for x in rs) / n, 3),
            "point_coverage": round(sum(x["point_hit"] / r["points"] for x, r in zip(rs, rows)) / n, 3),
            "avg_latency": round(sum(x["latency"] for x in rs) / n, 2),
        }
    print("\n=== ABLATION SUMMARY ===")
    for k, v in summary.items():
        print(k, v)
    out = HERE / "eval_complex_ablation.json"
    out.write_text(json.dumps({"cases": rows, "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
