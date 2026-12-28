"""超级复杂问题「答案要点覆盖率」评测（与 golden_set_curated.json 同口径）。

不再用 doc_id 死抠手写 gold，而是评检索到的完整上下文覆盖了多少必须答到的要点。
对照三组：生产默认 / 模型推荐（复用 stress_complex_queries_fair.json 的推荐清单）/ 全开增强。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

from src.rag import get_rag_pipeline  # noqa: E402
FAIR = json.loads((HERE / "stress_complex_queries_fair.json").read_text(encoding="utf-8"))

# 每题的答案要点：每个要点给同义词组，命中任一词即算该要点被上下文覆盖
POINTS = {
    "C1": [
        ["0.12MPa", "0.12 MPa", "压差0.12"],
        ["切换备用过滤器", "退出故障过滤器"],
        ["水合物", "冰堵"],
        ["压差大输量降", "压差增大", "输量下降"],
        ["升温", "加热"],
        ["注醇", "降压", "抑制剂"],
    ],
    "C2": [
        ["800目", "细砂纸", "研磨"],
        ["切换备用泵", "隔离故障泵"],
        ["冲洗线过滤器", "冲洗液通路", "冲洗过滤器"],
        ["叶轮磨损", "叶轮检修", "更换叶轮"],
        ["60℃", "温升"],
        ["30分钟", "巡检"],
    ],
    "C3": [
        ["雷诺数", "湍流"],
        ["热油清蜡", "清蜡"],
        ["5-8℃", "提高输送温度", "升温"],
        ["8泵组合", "泵组配置", "泵组合迭代"],
        ["超10%", "摩阻损失超"],
        ["15%", "单位输量能耗"],
        ["末站进站压头", "进站压头"],
    ],
    "C4": [
        ["年度检修", "检修运行分析报告", "G-E7"],
        ["机械密封", "密封副", "机封"],
        ["叶轮", "叶轮磨损"],
        ["清蜡", "结蜡"],
        ["检修周期", "预防性维护", "定检"],
        ["72h", "跟踪压力曲线", "巡检"],
    ],
    "C5": [
        ["结蜡", "清蜡", "蜡"],
        ["水合物", "冰堵", "结冰"],
        ["出站压力", "压差", "输量"],
        ["升温", "加热"],
        ["注醇", "降压", "抑制剂"],
        ["切换备用", "关阀", "隔离"],
    ],
    "C6": [
        ["雷诺数", "完全湍流区", "湍流"],
        ["管径", "管径变化"],
        ["黏度", "原油黏度"],
        ["沿程摩阻", "摩阻", "摩阻系数"],
        ["扬程", "泵站扬程"],
        ["允许偏差", "压力偏差", "偏差", "标准"],
    ],
}

ENHANCED = {
    "rerank": True, "graph": True, "refine": True,
    "multi": True, "decompose": True, "hyde": True,
}


def coverage(context: str, points: list[list[str]]) -> tuple[int, list[bool]]:
    text = (context or "").lower()
    hits = [any(syn.lower() in text for syn in group) for group in points]
    return sum(hits), hits


def main() -> None:
    p = get_rag_pipeline()
    report = []
    for c in FAIR["cases"]:
        cid = c["case"]["id"]
        q = c["case"]["query"]
        pts = POINTS[cid]
        rec_opts = c["modes"]["recommended"].get("options") or {}
        # 把中文标签映射回英文 option key
        label_to_key = {
            "强重排": "rerank", "图 RAG": "graph", "在线补全（HITL）": "refine",
            "多路查询": "multi", "问题分解": "decompose", "HyDE 假想答案": "hyde",
        }
        recommended = {label_to_key[k]: v for k, v in rec_opts.items() if k in label_to_key}
        modes = {"default": None, "recommended": recommended, "enhanced": ENHANCED}
        row = {"id": cid, "name": c["case"]["name"], "points_total": len(pts), "modes": {}}
        print(f"\n=== {cid} {c['case']['name']} ({len(pts)} 个要点) ===")
        for mode, opts in modes.items():
            t0 = time.perf_counter()
            r = p.retrieve(q, top_k=5, retrieval_options=opts)
            dt = round(time.perf_counter() - t0, 2)
            hit, detail = coverage(r.context, pts)
            rate = hit / len(pts)
            row["modes"][mode] = {"hit": hit, "rate": round(rate, 3), "detail": detail, "latency": dt}
            print(f"  {mode:11s} | 要点 {hit}/{len(pts)} ({rate:.0%}) | {dt:.2f}s")
        report.append(row)

    summary = {}
    for mode in ("default", "recommended", "enhanced"):
        rates = [r["modes"][mode]["rate"] for r in report]
        summary[mode] = {
            "avg_point_coverage": round(sum(rates) / len(rates), 3),
            "avg_latency": round(sum(r["modes"][mode]["latency"] for r in report) / len(report), 2),
        }
    print("\n=== SUMMARY (答案要点覆盖率) ===")
    for mode, s in summary.items():
        print(mode, s)

    out = HERE / "eval_complex_answer_points.json"
    out.write_text(json.dumps({"cases": report, "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
