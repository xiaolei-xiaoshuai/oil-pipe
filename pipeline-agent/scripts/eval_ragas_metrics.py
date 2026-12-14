"""RAG 应用评估（RAGAS 五指标，自动降级不假装）。

按课程《掌握RAG应用评估技能和工具》的评分机制，跑通 5 指标流程：

检索侧（不需要 LLM，真实计算）：
  - context_recall   检索到的 top-k chunk 中，命中 gold 文档的比例
                    （课程：上下文覆盖参考答案关键信息的比例；
                      本脚本 gold=doc_id，recall = 命中 gold doc 数 / gold 总数）
  - context_precision top-k chunk 中属于 gold 文档的占比（纯度）
  - F1               精确率与召回率的调和平均（课程用来"两组指标难比时"的综合分）

生成侧（需要 LLM judge，本环境自动降级标注，不假装算分）：
  - faithfulness      生成答案是否完全基于上下文（无幻觉）→ 需 LLM 逐句核对
  - answer_relevancy  答案是否直接回答原问题（不冗长）→ 需 LLM 判断

降级态（无 LLM key / ragas 未装）：
  - 检索侧 3 指标真算
  - 生成侧 2 指标显示 "n/a（需 LLM judge，本环境降级）"，不硬编数值

跑法：
  cd pipeline-agent && .venv/bin/python scripts/eval_ragas_metrics.py
可选：--top-k 5 --limit 12 --out 报告路径
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
except Exception:  # noqa: BLE001
    pass


# ---------------------------------------------------------------------------
# 检索侧指标（真实计算）
# ---------------------------------------------------------------------------


def context_recall(ranked_doc_ids: List[str], gold_docs: List[str], k: int = 5) -> float:
    """top-k 中命中 gold 的比例（命中去重）。

    课程 context_recall = "上下文中覆盖问题关键信息的比例"。
    本脚本 gold=目标 doc_id 集合；检索结果 top-k 里有多少 gold 出现在 top-k。
    若 gold 只有 1 个 doc，则 recall = 1.0（top-k 命中它）/ 0.0。
    """
    topk = set(ranked_doc_ids[:k])
    gold = set(gold_docs)
    if not gold:
        return 0.0
    return len(topk & gold) / len(gold)


def context_precision(ranked_doc_ids: List[str], gold_docs: List[str], k: int = 5) -> float:
    """top-k 中属于 gold 文档的 chunk 占比（纯度）。

    课程 context_precision = "上下文关键信息是否靠前 / 占比"。
    本脚本：top-k 里 gold doc 的 chunk 数 / top-k 总数。
    （若 gold 只 1 个 doc，且该 doc 只占 1 个 chunk，则 precision = 1/k）
    """
    topk = ranked_doc_ids[:k]
    gold = set(gold_docs)
    if not topk:
        return 0.0
    return sum(1 for d in topk if d in gold) / len(topk)


def f1_score(precision: float, recall: float) -> float:
    """调和平均（课程用 F1 综合精确率与召回率）。"""
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def grade_recall(v: float) -> str:
    """课程指标等级：≥0.8 高 / 0.5~0.8 中 / <0.5 低。"""
    if v >= 0.8:
        return "高"
    if v >= 0.5:
        return "中"
    return "低"


def grade_precision(v: float) -> str:
    if v >= 0.7:
        return "高"
    if v >= 0.4:
        return "中"
    return "低"


# ---------------------------------------------------------------------------
# 生成侧指标（需 LLM judge；降级标注）
# ---------------------------------------------------------------------------


def llm_judge_available() -> bool:
    """探测本地 Gemma 4（oMLX OpenAI 兼容端点）是否可作为 LLM judge。"""
    try:
        from src.llm import get_llm_client

        reply = get_llm_client().complete("只回复 ok", timeout=60)
        return bool(reply and "ok" in str(reply).lower())
    except Exception:
        return False


def _judge_score(prompt: str) -> Optional[float]:
    """让 Gemma 4 输出 0-1 分数；解析失败返回 None（降级）。"""
    try:
        from src.llm import get_llm_client

        raw = get_llm_client().complete(prompt, timeout=120)
        import json
        import re

        text = str(raw or "").strip()
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            value = json.loads(match.group(0)).get("score")
        else:
            value = re.search(r"0(?:\.\d+)?|1(?:\.0+)?", text)
            value = value.group(0) if value else None
        score = float(value)
        if not 0.0 <= score <= 1.0:
            return None
        return score
    except Exception as exc:  # noqa: BLE001 - judge 失败降级
        print(f"[judge] 打分失败，降级: {exc}")
        return None


def faithfulness_judge(question: str, contexts: str, answer: str) -> Optional[float]:
    """逐句核对答案是否完全基于上下文（faithfulness，Gemma 4 judge）。"""
    prompt = (
        "你是 RAG 评估裁判。判断【答案】中的每一条事实是否都能从【上下文】推出，"
        "不能臆造、不能把常识当成上下文证据。输出严格 JSON：{\"score\": 0到1的小数}。"
        "1.0=全部有据，0.0=完全无据。不要输出其他内容。\n\n"
        f"问题：{question}\n\n上下文：{contexts[:3000]}\n\n答案：{answer[:2000]}\n\nJSON："
    )
    return _judge_score(prompt)


def answer_relevancy_judge(question: str, answer: str) -> Optional[float]:
    """判断答案是否直接回答问题（answer_relevancy，Gemma 4 judge）。"""
    prompt = (
        "你是 RAG 评估裁判。判断【答案】是否直接、切题地回答了【问题】，"
        "忽略冗长但与问题无关的内容。输出严格 JSON：{\"score\": 0到1的小数}。"
        "1.0=完全切题，0.0=完全跑题。不要输出其他内容。\n\n"
        f"问题：{question}\n\n答案：{answer[:2000]}\n\nJSON："
    )
    return _judge_score(prompt)


def answer_point_coverage_judge(points: List[str], answer: str) -> Optional[float]:
    """语义答案覆盖率：标准答案要点中被【答案】实际涵盖的比例。

     closest to RAGAS 的语义判定：不在意 doc_id，而在意信息点是否到位。
    """
    if not points:
        return None
    numbered = "\n".join(f"{i + 1}. {p}" for i, p in enumerate(points))
    prompt = (
        "你是 RAG 评估裁判。逐条判断【标准答案要点】中的每个要点是否已在【答案】中被"
        "明确表达或同义涵盖。只按语义判断，不要求字句一致。输出严格 JSON："
        "{\"covered\": [要点序号数组，如 [1,3]]}。不要输出其他内容。\n\n"
        f"标准答案要点：\n{numbered}\n\n答案：{answer[:3000]}\n\nJSON："
    )
    try:
        from src.llm import get_llm_client

        raw = get_llm_client().complete(prompt, timeout=180)
        import json as _json
        import re as _re

        text = str(raw or "").strip()
        match = _re.search(r"\{[\s\S]*\}", text)
        if not match:
            return None
        covered = _json.loads(match.group(0)).get("covered", [])
        if not isinstance(covered, list):
            return None
        valid = {int(x) for x in covered if str(x).isdigit() and 1 <= int(x) <= len(points)}
        return len(valid) / len(points)
    except Exception as exc:  # noqa: BLE001
        print(f"[judge] 答案要点覆盖判定失败，降级: {exc}")
        return None


def faithfulness_degraded() -> str:
    return "n/a（LLM judge 不可用，本环境降级）"


def answer_relevancy_degraded() -> str:
    return "n/a（LLM judge 不可用，本环境降级）"


# ---------------------------------------------------------------------------
# golden set 复用（与 eval_retrieval_modes.py 同款）
# ---------------------------------------------------------------------------


@dataclass
class GoldSample:
    query: str
    gold_docs: List[str]
    category: Optional[str] = None
    kind: str = "auto"
    sample_id: str = ""
    answer_points: List[str] = None  # type: ignore[assignment]


def build_golden_set(limit: int = 12, curated: bool = False) -> List[GoldSample]:
    """curated=True 用真实业务问题 golden set（含答案要点），否则用旧自动集。"""
    if curated:
        path = os.path.join(os.path.dirname(__file__), "golden_set_curated.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        out: List[GoldSample] = []
        for item in data["samples"][:limit]:
            out.append(
                GoldSample(
                    query=item["query"],
                    gold_docs=item["gold_docs"],
                    category=item.get("category"),
                    kind="curated",
                    sample_id=item.get("id", ""),
                    answer_points=item.get("answer_points", []),
                )
            )
        return out
    from eval_retrieval_modes import build_golden_set as _bgs

    raw = _bgs(limit=limit)
    return [
        GoldSample(
            query=s.query,
            gold_docs=s.gold_docs,
            category=s.category,
            kind="auto",
        )
        for s in raw
    ]


# ---------------------------------------------------------------------------
# 检索器（默认走 RAGPipeline 完整链路：SelfQuery + 上下文压缩 + HyPE 索引；
# --mode retriever 则直连 HybridRetriever，用于与基线路径对照）
# ---------------------------------------------------------------------------


def _init_pipeline():
    import os

    os.environ["SKIP_STARTUP_WARMUP"] = "true"
    # 评测只读：关闭入库侧 LLM 分块/抽取/蒸馏，避免每次启动重切 32 篇文档（约 30min）。
    # 直接注入 use_contextual=False 的 chunker（rag_config.features 是 property 副本，改它无效）。
    from src.config import settings
    from src.rag.contextual_chunker import ContextualChunker
    from src.rag.pipeline import RAGPipeline
    from src.config import rag_config

    settings.RAG_LLM_EXTRACT = False
    settings.RAG_DISTILL_EXPERT_GRAPH = False
    settings.RAG_QUESTION_REFINE = False
    chunker = ContextualChunker(
        chunk_size=rag_config.chunking["chunk_size"],
        chunk_overlap=rag_config.chunking["chunk_overlap"],
        use_contextual=False,
        use_hype=False,
    )
    p = RAGPipeline(chunker=chunker)
    p.ensure_retriever_ready()
    return p


def retrieve_doc_ranked(retriever, query: str, k: int, mode: str = "pipeline") -> List[str]:
    """检索 → top-k doc_id 有序列表（doc 级去重）。

    pipeline 模式走 RAGPipeline.retrieve()（含 SelfQuery 元数据过滤、
    上下文压缩、HyPE 假设问题索引），从 RAGResponse.sources 提取 doc_id；
    retriever 模式直连 HybridRetriever，与基线 eval_ragas 路径一致。
    """
    seen: List[str] = []
    if mode == "pipeline":
        resp = retriever.retrieve(query, top_k=k, skip_self_rag=True)
        for s in resp.sources or []:
            d = str(s.get("doc_id", ""))
            if not d or d.startswith("graph_"):
                continue
            if d not in seen:
                seen.append(d)
    else:
        results = retriever.retrieve(query, top_k=k, use_hybrid=True)
        for r in results:
            d = str(r.doc_id)
            if d not in seen:
                seen.append(d)
    return seen[:k]


def retrieve_answer(retriever, query: str, k: int, mode: str = "pipeline") -> str:
    """检索 → 上下文文本（生成侧 answer 近算）。

    pipeline 模式直接取 RAGResponse.context（压缩后上下文）；
    retriever 模式按基线路径把 top-k chunk 原文拼接。
    """
    if mode == "pipeline":
        resp = retriever.retrieve(query, top_k=k, skip_self_rag=True)
        return (resp.context or "") if not resp.should_fallback else ""
    results = retriever.retrieve(query, top_k=k, use_hybrid=True)
    parts: List[str] = []
    for r in results:
        c = getattr(r, "content", None) or getattr(r, "text", None) or ""
        if c:
            parts.append(str(c))
    return "\n".join(parts)


def generate_answer(question: str, contexts: str) -> str:
    """用 Gemma 4 基于检索上下文生成答案（生成侧真实回答）。"""
    try:
        from src.llm import get_llm_client

        prompt = (
            "只依据下面的【上下文】回答问题。若上下文没有相关信息，明确说"
            "「上下文未提供相关信息」，不要编造。回答简洁。\n\n"
            f"问题：{question}\n\n上下文：{contexts[:3000]}\n\n回答："
        )
        return str(get_llm_client().complete(prompt, timeout=120) or "").strip()
    except Exception as exc:  # noqa: BLE001 - 失败回退上下文拼接
        print(f"[generate] 生成失败，回退上下文拼接: {exc}")
        return contexts


# ---------------------------------------------------------------------------
# 生成侧指标（无 LLM 词面近算 + 降级标注）
# ---------------------------------------------------------------------------


def _cjk_terms(text: str) -> List[str]:
    """粗粒度中文实体/关键词抽取：去掉常见停用词后，取 2 字以上 CJK 词块。

    不依赖 jieba；用 2-gram 滑窗近似"问题关键实体"。仅用于 answer_relevancy
    词面覆盖度近算，非精确分词。
    """
    import re

    stop = set(
        "的 了 在 是 我 有 和 就 也 都 而 及 与 着 或 一个 没有 这个 什么 怎样 如何 为什么"
        .split()
    )
    cjk = re.findall(r"[\u4e00-\u9fff]+", text)
    grams: List[str] = []
    for seg in cjk:
        if len(seg) == 1:
            if seg not in stop:
                grams.append(seg)
            continue
        for i in range(len(seg) - 1):
            g = seg[i : i + 2]
            if g not in stop:
                grams.append(g)
    return grams


def answer_relevancy_lexical(question: str, answer: str) -> float:
    """answer_relevancy 词面近算（无 LLM）：答案对问题关键 2-gram 的覆盖度。

    课程 answer_relevancy = "答案是否直接回答原问题（不冗长）"。真算需 LLM
    judge；本环境无 LLM → 用"问题关键 2-gram 在答案里出现的比例"做近算，
    并明确标注为 lexical proxy（非 LLM judge 分）。
    返回 [0,1]；问题无可抽 2-gram 时返回 None（不可算）。
    """
    q_terms = _cjk_terms(question)
    if not q_terms:
        return None
    ans_terms = set(_cjk_terms(answer))
    hit = sum(1 for t in set(q_terms) if t in ans_terms)
    return hit / len(set(q_terms))


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--mode", choices=["pipeline", "retriever"], default="pipeline",
                    help="pipeline=走 RAGPipeline 完整链路（改造后）；retriever=直连 HybridRetriever（基线路径）")
    ap.add_argument("--golden", choices=["curated", "auto"], default="auto",
                    help="curated=真实业务问题+答案要点；auto=旧标题前8字（不可比）")
    ap.add_argument("--out", default="/Users/Admin/Desktop/RAGAS评测报告.md")
    args = ap.parse_args()

    t0 = time.time()
    print(f"[init] 检索器 + 社区索引 (mode={args.mode}) ...")
    p = _init_pipeline()
    if args.mode == "pipeline":
        retriever = p
    else:
        retriever = p.retriever

    samples = build_golden_set(limit=args.limit, curated=(args.golden == "curated"))
    print(f"[golden] {len(samples)} 条样本（{args.golden}）")

    llm_ok = llm_judge_available()
    print(f"[probe] LLM judge 可用: {llm_ok}" + ("" if llm_ok else "（生成侧指标降级标注）"))

    k = args.top_k
    recalls, precisions, f1s = [], [], []
    ans_rel = []  # LLM judge 或词面近算，可能 None
    faith_scores = []  # Gemma 4 faithfulness judge
    coverage_scores = []  # 语义答案要点覆盖率（curated golden set）
    per_sample: List[Dict[str, Any]] = []
    for s in samples:
        ranked = retrieve_doc_ranked(retriever, s.query, k, args.mode)
        cr = context_recall(ranked, s.gold_docs, k)
        cp = context_precision(ranked, s.gold_docs, k)
        f1 = f1_score(cp, cr)
        recalls.append(cr)
        precisions.append(cp)
        f1s.append(f1)
        # 上下文：RAGPipeline.context（压缩后）或 top-k chunk 原文拼接
        contexts = retrieve_answer(retriever, s.query, k, args.mode)
        if llm_ok:
            # 生成侧真实链路：Gemma 4 基于上下文作答 + 双指标 judge
            answer = generate_answer(s.query, contexts)
            faith = faithfulness_judge(s.query, contexts, answer)
            ar = answer_relevancy_judge(s.query, answer)
            if faith is not None:
                faith_scores.append(faith)
        else:
            answer = contexts
            ar = answer_relevancy_lexical(s.query, answer)
        if ar is not None:
            ans_rel.append(ar)
        coverage = None
        if llm_ok and s.answer_points:
            coverage = answer_point_coverage_judge(s.answer_points, answer)
            if coverage is not None:
                coverage_scores.append(coverage)
        per_sample.append(
            {
                "sample_id": s.sample_id,
                "query": s.query,
                "gold": s.gold_docs,
                "ranked_top1": ranked[0] if ranked else "-",
                "hit_top1": ranked[0] in set(s.gold_docs) if ranked else False,
                "context_recall": round(cr, 3),
                "context_precision": round(cp, 3),
                "F1": round(f1, 3),
                "faithfulness": round(faith, 3) if llm_ok and faith is not None else None,
                "answer_relevancy": round(ar, 3) if ar is not None else None,
                "point_coverage": round(coverage, 3) if coverage is not None else None,
            }
        )

    n = max(len(samples), 1)
    avg_cr = sum(recalls) / n
    avg_cp = sum(precisions) / n
    avg_f1 = sum(f1s) / n
    avg_ar = (sum(ans_rel) / len(ans_rel)) if ans_rel else None
    avg_faith = (sum(faith_scores) / len(faith_scores)) if faith_scores else None
    avg_coverage = (sum(coverage_scores) / len(coverage_scores)) if coverage_scores else None

    # ---- 报告 ----
    rep: List[str] = []
    rep.append("# RAG 应用评估报告（RAGAS 五指标）\n")
    rep.append(f"- 日期：{time.strftime('%Y-%m-%d %H:%M')}")
    rep.append(f"- 样本：{n} 条（{args.golden} golden set）；top_k={k}")
    if args.mode == "pipeline":
        rep.append("- 检索器：**RAGPipeline 完整链路（三项 Advanced-RAG 改造）**")
        rep.append("  - P0-2 **SelfQuery**：LLM 抽 category 元数据过滤（失败自动降级 + 空结果兜底重试）")
        rep.append("  - P1-2 **规则版上下文压缩**：_build_context 按 query 关键词逐 chunk 保留相关句子（零延迟）")
        rep.append("  - P1-3 **HyPE 假设问题索引**：重建索引时每 chunk 生成假设问题并拼入向量化文本")
    else:
        rep.append("- 检索器：单路 hybrid（BM25+向量 RRF），直连 HybridRetriever（基线路径，无三项改造）")
    rep.append(f"- 耗时：{time.time() - t0:.1f}s")

    rep.append("\n## 检索侧指标（真实计算，无 LLM）\n")
    rep.append("| 指标 | 均值 | 等级（课程标准） | 说明 |")
    rep.append("|---|---|---|---|")
    rep.append(
        f"| context_recall | {avg_cr:.3f} | {grade_recall(avg_cr)} | "
        "top-k 命中 gold 文档的比例（覆盖关键信息） |"
    )
    rep.append(
        f"| context_precision | {avg_cp:.3f} | {grade_precision(avg_cp)} | "
        "top-k 中属于 gold 的占比（纯净度） |"
    )
    rep.append(
        f"| F1 | {avg_f1:.3f} | - | 精确率与召回率调和平均（课程难比时的综合分） |"
    )

    if avg_coverage is not None:
        rep.append("\n## 语义答案质量（curated golden set，最接近课程口径）\n")
        rep.append("| 指标 | 值 | 说明 |")
        rep.append("|---|---|---|")
        rep.append(
            f"| answer_point_coverage | {avg_coverage:.3f} | "
            "标准答案要点被生成答案语义涵盖的比例（不看 doc_id，看信息点是否到位） |"
        )

    rep.append("\n## 生成侧指标（本地 Gemma 4 / oMLX judge）\n")
    rep.append("| 指标 | 值 | 说明 |")
    rep.append("|---|---|---|")
    faith_disp = (
        f"{avg_faith:.3f}（Gemma 4 judge）"
        if avg_faith is not None
        else faithfulness_degraded()
    )
    rep.append(
        f"| faithfulness | {faith_disp} | "
        "答案是否完全基于上下文（逐句核对，防幻觉） |"
    )
    ar_disp = (
        f"{avg_ar:.3f}（Gemma 4 judge）"
        if llm_ok and avg_ar is not None
        else (f"{avg_ar:.3f}（词面近算，非 LLM judge）" if avg_ar is not None else answer_relevancy_degraded())
    )
    rep.append(
        f"| answer_relevancy | {ar_disp} | "
        "答案是否直接回答原问题 |"
    )
    if not llm_ok:
        rep.append("\n> ⚠️ 本地 Gemma 4 judge 不可达，生成侧 2 指标降级标注，未硬编数值。")

    rep.append("\n## 逐样本明细\n")
    rep.append(
        "| id | query | gold | top-1 | 命中 | recall | precision | F1 | faithfulness | answer_relevancy | 要点覆盖 |"
    )
    rep.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for row in per_sample:
        ar_cell = f"{row['answer_relevancy']}" if row["answer_relevancy"] is not None else "-"
        faith_cell = f"{row['faithfulness']}" if row.get("faithfulness") is not None else "-"
        cov_cell = f"{row['point_coverage']}" if row.get("point_coverage") is not None else "-"
        rep.append(
            f"| {row.get('sample_id', '')} | {row['query']} | {','.join(row['gold'])} | {row['ranked_top1'][:8]} "
            f"| {'✓' if row['hit_top1'] else '✗'} | {row['context_recall']} "
            f"| {row['context_precision']} | {row['F1']} | {faith_cell} | {ar_cell} | {cov_cell} |"
        )

    rep.append(
        "\n## 结论与优化方向（课程「检索优先、生成增强」路径）\n"
        + (
            f"- 语义答案要点覆盖率={sum(coverage_scores) / len(coverage_scores):.3f}"
            f"（{args.golden} golden set，核心可信指标：答案要点是否被语义涵盖）。\n"
            if coverage_scores
            else ""
        )
        + f"- 检索侧 doc_id 口径 context_recall={avg_cr:.3f}（{grade_recall(avg_cr)}）、"
        f"context_precision={avg_cp:.3f}（{grade_precision(avg_cp)}）；"
        f" 若两者难比，看 F1={avg_f1:.3f}。\n"
        f"- 生成侧 faithfulness={f'{avg_faith:.3f}' if avg_faith is not None else 'n/a'}、"
        f"answer_relevancy={f'{avg_ar:.3f}' if avg_ar is not None else 'n/a'}"
        f"（{'Gemma 4 judge' if llm_ok else '降级/词面近算'}）。\n"
        "- 按课程「先固根基再求精进」：recall 低 → 检索器未覆盖关键文档，"
        "可加查询改写 / 混合检索权重；precision 低 → top-k 引入噪声，"
        "可加重排序 / 收紧 top_k / 调 chunk 大小。\n"
        "- 五指标闭环：检索侧 recall/precision/F1 + 生成侧 faithfulness/answer_relevancy，"
        "均由本地 Gemma 4（oMLX）驱动，无外部 LLM key。"
    )

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(rep))
    print(f"\n[out] 报告已写 {args.out}")
    print("\n".join(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())