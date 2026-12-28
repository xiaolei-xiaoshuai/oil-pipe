"""按课程 L2-15 的 RAGAS 四项指标真测（本地 Gemma 4 做 LLM judge）。

覆盖 14 条单跳 + 6 条超复杂，计算：
- context_recall：参考答案要点被上下文覆盖的比例（LLM 判定）
- context_precision：检索上下文块与问题直接相关的比例（LLM 判定，含 RAGAS 加权）
- faithfulness：答案中的事实陈述受上下文支持的比例（LLM 判定）
- answer_relevancy：答案生成的问题与原问题的向量相似度（RAGAS 标准做法）

结果存 scripts/eval_ragas_course.json，并按课程等级（高/中/低）标注。
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(HERE.parent / ".env")

from src.llm import get_llm_client  # noqa: E402
from src.rag import get_rag_pipeline  # noqa: E402
from src.rag.embeddings import get_embeddings  # noqa: E402
from src.agents.knowledge_agent import get_knowledge_agent  # noqa: E402

SINGLE = json.loads((HERE / "golden_set_curated.json").read_text(encoding="utf-8"))["samples"]
COMPLEX = json.loads((HERE / "stress_complex_queries_fair.json").read_text(encoding="utf-8"))["cases"]
COMPLEX_POINTS = {
    "C1": ["过滤器压差0.12MPa的排查顺序", "切换备用过滤器并退出故障过滤器", "区分过滤器堵塞与水合物冰堵的判据",
           "压差大输量降等典型症状", "升温加热处置", "注醇/降压/抑制剂处置"],
    "C2": ["800目以上细砂纸研磨端面", "切换备用泵并隔离故障泵", "恢复冲洗液通路并检查冲洗线过滤器",
           "叶轮磨损使同转速扬程下降", "温升不超过60℃", "启动后30分钟巡检"],
    "C3": ["雷诺数流态判断", "热油清蜡计划", "提高输送温度5-8℃降低黏度", "8种泵组合迭代寻优",
           "摩阻损失超10%基准触发清蜡", "单位输量能耗超基准15%", "末站进站压头保障"],
    "C4": ["年度检修报告与2025年度检修运行分析", "机械密封相关检修项目", "叶轮检修更换",
           "清蜡/管道结垢处理", "预防性维护周期", "恢复后跟踪72h压力曲线"],
    "C5": ["结蜡与冰堵的区分", "水合物形成条件与征兆", "压差与输量变化判据", "升温加热处置",
           "注醇/降压/加抑制剂", "切换备用/关阀隔离"],
    "C6": ["完全湍流区与雷诺数", "管径变化对摩阻的影响", "原油黏度对摩阻的影响",
           "沿程摩阻与泵站扬程关系", "工程标准允许压力偏差", "标准规范取值"],
}


def ask(prompt: str, system: str = "你是严谨的 RAG 评估员，只输出严格 JSON，不要解释。") -> str:
    return get_llm_client().complete(prompt, system=system, timeout=90.0) or ""


def parse_json(text: str) -> dict:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return {}
    try:
        return json.loads(text[start : end + 1])
    except Exception:  # noqa: BLE001
        return {}


def parse_list(text: str) -> list[str]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        arr = json.loads(text[start : end + 1])
        return [str(x).strip() for x in arr if str(x).strip()]
    except Exception:  # noqa: BLE001
        return []


def grade(value: float, high: float, mid: float) -> str:
    return "高" if value >= high else ("中" if value >= mid else "低")


def main() -> None:
    p = get_rag_pipeline()
    agent = get_knowledge_agent()
    emb = get_embeddings()
    results = []
    only_complex = "--only-complex" in sys.argv
    use_decompose = "--decompose" in sys.argv
    items = ([] if only_complex else [(s["id"], s["query"], s["answer_points"]) for s in SINGLE]) + [
        (c["case"]["id"], c["case"]["query"], COMPLEX_POINTS[c["case"]["id"]]) for c in COMPLEX
    ]
    for idx, (cid, q, points) in enumerate(items, 1):
        t0 = time.perf_counter()
        opts = (
            {"rerank": True, "graph": True, "refine": True, "multi": False, "decompose": True, "hyde": False}
            if use_decompose else None
        )
        rag = p.retrieve(q, top_k=5, skip_self_rag=True, retrieval_options=opts)
        answer = agent._generate_answer(q, rag)
        context = rag.context or ""
        chunks = [seg.strip() for seg in context.split("\n---\n") if seg.strip()][:5]
        ptxt = "\n".join(f"[{i+1}] {c[:600]}" for i, c in enumerate(chunks))
        point_txt = "\n".join(f"{i+1}. {pt}" for i, pt in enumerate(points))

        # 1) faithfulness：先抽陈述并逐条判是否受上下文支持（一次调用）
        f_raw = ask(
            f"上下文：\n{context[:4000]}\n\n答案：\n{answer[:2000]}\n\n"
            "任务：从答案中抽取最多4条独立的事实陈述，逐条判断该陈述是否完全可由上下文支持。"
            '输出严格 JSON：{"claims":[{"claim":"...","supported":true/false}]}'
        )
        claims = parse_json(f_raw).get("claims") or []
        faith = (
            sum(1 for c in claims if c.get("supported") is True) / len(claims)
            if claims else 0.0
        )

        # 2) answer_relevancy：由答案反生成 3 个问题，算与原问题的向量相似度
        qs = parse_list(ask(
            f"答案：\n{answer[:1500]}\n\n任务：写出这个答案可以直接回答的3个问题。"
            '只输出 JSON 字符串数组，如 ["问题1","问题2","问题3"]'
        ))[:3]
        if qs:
            v0 = emb.embed_query(q)
            vs = emb.embed_documents(qs)
            import numpy as np
            v0 = np.asarray(v0, dtype=float)
            sims = [float(np.dot(v0, np.asarray(v, dtype=float)) / (np.linalg.norm(v0) * np.linalg.norm(v) + 1e-9)) for v in vs]
            relevancy = sum(sims) / len(sims)
        else:
            relevancy = 0.0

        # 3) context_precision：判每块上下文是否与问题直接相关
        cp_raw = ask(
            f"问题：{q}\n\n检索片段：\n{ptxt}\n\n"
            "任务：逐条判断每个片段是否包含与回答该问题直接相关的信息。"
            '输出严格 JSON：{"relevant":[1,3]}（只列相关片段编号）'
        )
        rel = {int(x) for x in parse_json(cp_raw).get("relevant", []) if str(x).isdigit()}
        cp = len(rel & set(range(1, len(chunks) + 1))) / len(chunks) if chunks else 0.0
        # RAGAS 加权 precision：相关块按 1/(rank+1) 加权归一化
        cp_weighted = (
            sum(1 / (i + 1) for i in range(len(chunks)) if (i + 1) in rel)
            / sum(1 / (i + 1) for i in range(len(chunks)))
            if chunks else 0.0
        )

        # 4) context_recall：参考答案要点是否被上下文覆盖
        cr_raw = ask(
            f"上下文：\n{context[:4000]}\n\n参考答案要点：\n{point_txt}\n\n"
            "任务：逐条判断每个要点是否在上下文中被覆盖（语义等价即可）。"
            '输出严格 JSON：{"covered":[1,2]}（只列覆盖的要点编号）'
        )
        cov = {int(x) for x in parse_json(cr_raw).get("covered", []) if str(x).isdigit()}
        cr = len(cov & set(range(1, len(points) + 1))) / len(points)

        row = {
            "id": cid, "query": q[:60],
            "context_recall": round(cr, 3), "context_precision": round(cp_weighted, 3),
            "context_precision_plain": round(cp, 3),
            "faithfulness": round(faith, 3), "answer_relevancy": round(relevancy, 3),
            "claims": len(claims), "chunks": len(chunks), "points": len(points),
            "latency": round(time.perf_counter() - t0, 2),
        }
        results.append(row)
        print(
            f"{idx:2d}/{len(items)} {cid:6s} | CR={cr:.3f} CP={cp_weighted:.3f}(plain {cp:.3f})"
            f" Faith={faith:.3f} AR={relevancy:.3f} | {row['latency']}s",
            flush=True,
        )

    summary = {}
    for key, high, mid in [
        ("context_recall", 0.8, 0.5), ("context_precision", 0.7, 0.4),
        ("faithfulness", 0.9, 0.7), ("answer_relevancy", 0.9, 0.7),
    ]:
        avg = sum(r[key] for r in results) / len(results)
        summary[key] = {"avg": round(avg, 3), "grade": grade(avg, high, mid)}
    keys = ("context_recall", "context_precision", "faithfulness", "answer_relevancy")
    single_rows = [] if only_complex else results[:14]
    complex_rows = results[14:] if not only_complex else results
    single_avg = {k: round(sum(r[k] for r in single_rows) / len(single_rows), 3) for k in keys} if single_rows else {}
    complex_avg = {k: round(sum(r[k] for r in complex_rows) / len(complex_rows), 3) for k in keys}
    suffix = "_decompose" if use_decompose else ("_after_prompt" if only_complex else "")
    out = HERE / f"eval_ragas_course{suffix}.json"
    out.write_text(
        json.dumps({"summary": summary, "single_14": single_avg, "complex_6": complex_avg, "cases": results},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n=== SUMMARY (课程等级) ===")
    for k, v in summary.items():
        print(k, v)
    print("single_14:", single_avg)
    print("complex_6:", complex_avg)
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
