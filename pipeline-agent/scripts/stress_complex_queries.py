"""超级复杂问题联合检索压测（公平口径）：生产默认 / 模型推荐 / 用户自选全开 三组对照。

公平口径：
- graph_N / database_N 是图谱与数据库辅助推理结果，不是知识库文档，
  不计入 precision 分母，单独统计条数；
- 每题标 1~2 篇「核心必中」文档，主指标 = 核心命中率 + gold 召回率；
- 辅助指标 = 真实文档 precision（分母只算真实知识库文档）。

真实请求 8101 的 /knowledge/auto-route 与 /knowledge/search，
结果存 scripts/stress_complex_queries_fair.json。
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path

BASE = os.environ.get("AGENT_BASE", "http://127.0.0.1:8101")
HDR = {"Content-Type": "application/json", "Authorization": "Bearer local-test"}

CASES = [
    {
        "id": "C1",
        "name": "冬季复合故障（过滤器+冰堵+压力输量异常）",
        "query": (
            "冬季输油时入口过滤器压差持续升高到0.12MPa，出站压力异常上升、输量明显下降，"
            "同时怀疑发生水合物冰堵；请按优先级说明排查顺序、关键判据、对应处置步骤和跟踪指标，"
            "并说明哪些症状容易与过滤器堵塞混淆？"
        ),
        "gold": ["04430bda72fa", "56b057bf88c6", "bc8ddc028bf4", "42fd07518c87"],
        "core": ["04430bda72fa", "56b057bf88c6"],
    },
    {
        "id": "C2",
        "name": "机封抢修后并发异常（温升+冲洗线+叶轮磨损）",
        "query": (
            "某泵站机械密封泄漏抢修后运行30分钟温升超过60℃，同时发现冲洗线过滤器堵塞、"
            "叶轮磨损导致同转速扬程下降；请分析三者之间的因果链，说明应先处理哪一个、"
            "各自对应的验收标准，以及未处理会影响哪些能耗与末站压头指标？"
        ),
        "gold": ["2b37f768c840", "04430bda72fa", "1c5ae7d0a475"],
        "core": ["2b37f768c840", "1c5ae7d0a475"],
    },
    {
        "id": "C3",
        "name": "摩阻+能耗+末站压头+雷诺数+清蜡+泵组优化",
        "query": (
            "管道摩阻损失超过基准10%、单位输量能耗超基准15%、末站进站压头同时偏低时，"
            "如何结合雷诺数流态判断、热油清蜡计划与8种泵组合优化，给出一套联合处置方案？"
            "需要用到哪些计算公式和判断阈值？"
        ),
        "gold": ["f10556fa8a41", "228841109a14", "0326ea0c8685", "02b2c1119dd7"],
        "core": ["f10556fa8a41", "228841109a14"],
    },
    {
        "id": "C4",
        "name": "年度检修报告与故障案例的预防性维护对照",
        "query": (
            "对比年度检修报告、2025年度检修运行分析报告与G-E1机封泄漏、G-E4出口压力下降根因处置，"
            "哪些检修项目能够预防机械密封泄漏和出口压力缓降？各自对应的预防性维护周期和验收要点是什么？"
        ),
        "gold": ["93a4535a292e", "465e9dd71e50", "2b37f768c840", "1c5ae7d0a475"],
        "core": ["93a4535a292e", "465e9dd71e50"],
    },
    {
        "id": "C5",
        "name": "口语化词汇鸿沟（蜡堵/冰堵/阀操作）",
        "query": (
            "天冷了管子堵了、泵也打不上压力，到底该先关哪个阀、怎么判断是结蜡还是结冰？"
            "要是弄错了会有什么危险？"
        ),
        "gold": ["56b057bf88c6", "bc8ddc028bf4", "20b77ddfc180", "04430bda72fa"],
        "core": ["56b057bf88c6", "bc8ddc028bf4"],
    },
    {
        "id": "C6",
        "name": "规范+公式混合（湍流区参数影响与允许偏差）",
        "query": (
            "在完全湍流区，管径、输量和原油黏度变化分别怎样影响沿程摩阻和泵站所需扬程？"
            "相关工程标准对泵站出口压力偏差和运行参数波动的允许范围是如何规定的？"
        ),
        "gold": ["228841109a14", "c388140d9d07", "f10556fa8a41", "02b2c1119dd7"],
        "core": ["228841109a14", "c388140d9d07"],
    },
]

ENHANCED = {
    "rerank": True,
    "graph": True,
    "refine": True,
    "multi": True,
    "decompose": True,
    "hyde": True,
}


def post(path: str, body: dict) -> tuple[float, dict]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        BASE + path, data=json.dumps(body, ensure_ascii=False).encode(), headers=HDR
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read())
    return round(time.perf_counter() - t0, 2), data


def score(ids: list[str], gold: list[str], core: list[str]) -> dict:
    """公平口径：只按真实知识库文档计分，图谱/数据库辅助条目不罚分。"""
    gold_set, core_set = set(gold), set(core)
    all_got = list(dict.fromkeys(ids))  # 保序去重
    virtual = [x for x in all_got if x.startswith(("graph_", "database_"))]
    got = [x for x in all_got if x not in virtual]

    hit = len(gold_set & set(got))
    core_hit = len(core_set & set(got))
    recall = hit / len(gold_set)
    core_rate = core_hit / len(core_set)
    precision = hit / len(got) if got else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "core_hit": core_hit,
        "core_total": len(core_set),
        "core_rate": round(core_rate, 3),
        "recall": round(recall, 3),
        "precision": round(precision, 3),
        "f1": round(f1, 3),
        "hit": hit,
        "gold_total": len(gold_set),
        "real_docs": len(got),
        "virtual_sources": len(virtual),
        "got": got,
        "virtual": virtual,
    }


def main() -> None:
    report = []
    for case in CASES:
        q = case["query"]
        dt_route, route = post("/api/v1/knowledge/auto-route", {"question": q, "top_k": 5})
        rec_options = route.get("recommended_options") or {}
        print(f"\n=== {case['id']} {case['name']} ===")
        print(
            f"auto-route {dt_route}s | {route.get('route')} | reason={route.get('reason', '')[:60]}"
        )
        print(f"  推荐项={[k for k, v in rec_options.items() if v]} | {route.get('option_reason', '')[:60]}")

        per_mode = {}
        for mode, opts in [
            ("default", None),
            ("recommended", rec_options or None),
            ("enhanced", ENHANCED),
        ]:
            body = {"query": q, "top_k": 5}
            if opts:
                body["retrieval_options"] = opts
            dt, res = post("/api/v1/knowledge/search", body)
            ids = [x.get("doc_id", "") for x in (res.get("results") or [])]
            sc = score(ids, case["gold"], case["core"])
            sc["latency"] = dt
            sc["total"] = res.get("total")
            sc["options"] = (res.get("route_trace") or {}).get("retrieval_options")
            per_mode[mode] = sc
            print(
                f"  {mode:11s} | {dt:5.2f}s | 核心 {sc['core_hit']}/{sc['core_total']}"
                f" | gold {sc['hit']}/{sc['gold_total']} | 真实文档P={sc['precision']:.3f}"
                f" F1={sc['f1']:.3f} | 辅助条目={sc['virtual_sources']}"
            )
        report.append({"case": case, "route": route, "modes": per_mode})

    summary = {}
    for mode in ("default", "recommended", "enhanced"):
        rows = [r["modes"][mode] for r in report]
        n = len(rows)
        summary[mode] = {
            "core_hit_rate": round(sum(r["core_rate"] for r in rows) / n, 3),
            "avg_gold_recall": round(sum(r["recall"] for r in rows) / n, 3),
            "avg_real_precision": round(sum(r["precision"] for r in rows) / n, 3),
            "avg_f1": round(sum(r["f1"] for r in rows) / n, 3),
            "core_all_hit_rate": round(sum(1 for r in rows if r["core_hit"] == r["core_total"]) / n, 3),
            "avg_virtual_sources": round(sum(r["virtual_sources"] for r in rows) / n, 2),
            "avg_latency": round(sum(r["latency"] for r in rows) / n, 2),
        }
    print("\n=== SUMMARY (公平口径) ===")
    for mode, s in summary.items():
        print(mode, s)

    out = Path(__file__).with_name("stress_complex_queries_fair.json")
    out.write_text(
        json.dumps({"cases": report, "summary": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
