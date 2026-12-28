#!/usr/bin/env python3
"""生成侧抽样评测（临时 CMRC 库）：baseline vs combined，各 N 条（默认 30）。

流程：同一问题在两配置下检索 top5 → 组 context → 本地 Gemma 4 生成答案 → 评分：
  ① 客观指标（纯计算，无 LLM）：
     - retrieval_recall（top5 是否命中 gold 段落）
     - EM / char-F1（对 answer_points，CMRC 风格字符级）——原始完整回答口径
     - EM_x / F1_x ——第二跳 Gemma 抽取最小答案片段后的口径（抽取失败回退原答案）；
       两个口径同时报告，防止长句回答掩盖真实命中
  ② 本地 Gemma judge（faithfulness / answer_relevancy，0-10 → 归一化）

隔离措施与 index_cmrc_kb.py 完全一致（临时 collection + 图谱 no-op + BM25 冻结）。
跑法：
  cd pipeline-agent && .venv/bin/python eval_tmp/generation_cmrc.py
环境变量 GEN_LIMIT 控制每配置样本数（默认 30）。
"""
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

os.environ["SKIP_STARTUP_WARMUP"] = "true"
os.environ["MILVUS_COLLECTION"] = "pipeline_knowledge_eval_tmp"

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from src.config import settings

settings.RAG_LLM_EXTRACT = False
settings.RAG_DISTILL_EXPERT_GRAPH = False
settings.RAG_QUESTION_REFINE = False

from src.rag.community_vector_store import CommunityVectorStore
from src.rag.edge_collection import EdgeVectorStore

CommunityVectorStore.DEFAULT_COLLECTION = "pipeline_knowledge_eval_communities"
EdgeVectorStore.DEFAULT_COLLECTION = "pipeline_knowledge_eval_edges"

from src.knowledge_graph.builder import KnowledgeGraphBuilder

KnowledgeGraphBuilder.sync_to_database = lambda self, clear_existing=True: None

from src.rag.contextual_chunker import ContextualChunker
from src.rag.pipeline import RAGPipeline

KB = str(ROOT / "eval_tmp" / "cmrc_kb")

CONFIGS = {
    "baseline": dict(multi_query=False, decompose=False, hyde=False, graph_community=False, graph_edge_vectors=False),
    "combined": dict(multi_query=True, decompose=True, hyde=True, graph_community=True, graph_edge_vectors=True),
}


def apply(cfg):
    settings.RAG_MULTI_QUERY = cfg["multi_query"]
    settings.RAG_DECOMPOSE = cfg["decompose"]
    settings.RAG_HYDE = cfg["hyde"]
    settings.RAG_GRAPH_COMMUNITY = cfg["graph_community"]
    settings.RAG_GRAPH_EDGE_VECTORS = cfg["graph_edge_vectors"]


# ---------- 客观指标（字符级，CMRC 风格） ----------
def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text)


def em_score(answer: str, answer_points) -> float:
    a = _norm(answer)
    return 1.0 if any(_norm(p) == a for p in answer_points) else 0.0


def char_f1(answer: str, answer_points) -> float:
    a = Counter(_norm(answer))
    best = 0.0
    for p in answer_points:
        g = Counter(_norm(p))
        if not a or not g:
            continue
        overlap = sum((a & g).values())
        if overlap == 0:
            continue
        prec = overlap / sum(a.values())
        rec = overlap / sum(g.values())
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


# ---------- 本地 Gemma 生成 + judge ----------
def gemma_chat(messages, max_tokens=1024, temperature=0.0):
    from openai import OpenAI

    client = OpenAI(
        base_url=settings.OPENAI_API_BASE,
        api_key=settings.OPENAI_API_KEY or "local",
    )
    resp = client.chat.completions.create(
        model=settings.LLM_MODEL,
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return (resp.choices[0].message.content or "").strip()


GEN_PROMPT = """你是一个严谨的阅读理解助手。请仅根据下面的参考资料回答问题，用一两句话直接给出答案，不要编造资料中没有的内容。

参考资料：
{context}

问题：{question}
答案："""

EXTRACT_PROMPT = """从下面的回答中抽取问题的最小答案片段（短语或数值），用于与标准答案做精确比对。
只输出答案本身，不要句子、不要解释、不要标点前后缀、不要重复问题。
若回答中没有明确答案，输出原文中回答的核心事实。

问题：{question}
回答：{answer}
抽取结果："""


def extract_span(question: str, answer: str) -> str:
    """第二跳 Gemma：从完整句回答里抽最小答案片段；失败/为空返回 ""（调用方回退原答案）。"""
    try:
        raw = gemma_chat(
            [{"role": "user", "content": EXTRACT_PROMPT.format(question=question, answer=answer)}],
            max_tokens=64,
            temperature=0.0,
        )
    except Exception:  # noqa: BLE001
        return ""
    raw = (raw or "").strip()
    # 剥掉模型可能带上的前缀/引号/尾句号
    raw = re.sub(r"^(抽取结果|答案|结果)[:：]\s*", "", raw)
    raw = raw.strip().strip("`\"'“”").strip()
    raw = re.sub(r"[。；;]$", "", raw).strip()
    return raw


JUDGE_PROMPT = """你是严格的评测员。根据参考资料判断学生答案的质量。

参考资料：
{context}

问题：{question}
学生答案：{answer}

请只输出一个 JSON（不要其他文字）：
{{"faithfulness": <0-10整数，答案是否完全被资料支持，10=全部有据，0=纯属编造>,
  "relevancy": <0-10整数，答案是否切题回答了问题，10=完全切题>}}"""


def judge_scores(context, question, answer):
    raw = gemma_chat(
        [{"role": "user", "content": JUDGE_PROMPT.format(context=context, question=question, answer=answer)}],
        max_tokens=64,
        temperature=0.0,
    )
    m = re.search(r"\{[^{}]*\}", raw, re.S)
    if not m:
        return None, None
    try:
        j = json.loads(m.group(0))
        return float(j.get("faithfulness", -1)) / 10.0, float(j.get("relevancy", -1)) / 10.0
    except Exception:  # noqa: BLE001
        return None, None


def main() -> None:
    limit = int(os.environ.get("GEN_LIMIT", "30"))
    samples = json.load(open(ROOT / "eval_tmp" / "golden_set_cmrc.json", encoding="utf-8"))["samples"][:limit]

    p = RAGPipeline(
        chunker=ContextualChunker(chunk_size=512, chunk_overlap=50, use_contextual=False, use_hype=False)
    )
    n = p.ensure_retriever_ready(KB)
    p.sync_sparse_index_if_needed = lambda *a, **k: n
    print(f"[init] collection={p.vector_store.collection_name} BM25 chunks={n} samples={len(samples)}", flush=True)

    all_rows = {}
    for name, cfg in CONFIGS.items():
        apply(cfg)
        rows = []
        t_cfg = time.time()
        for s in samples:
            t0 = time.time()
            try:
                resp = p.retrieve(s["query"], top_k=5, skip_self_rag=True)
                ids = []
                for src in resp.sources or []:
                    d = str(src.get("doc_id", ""))
                    if d and not d.startswith("graph_") and d not in ids:
                        ids.append(d)
                recall = 1.0 if set(ids) & set(s["gold_docs"]) else 0.0
                context = (resp.context or "").strip()
                if not context:
                    rows.append(dict(id=s["id"], recall=0.0, em=0.0, f1=0.0, em_x=0.0, f1_x=0.0,
                                     faith=None, rel=None, answer="", ids=ids, note="empty_context"))
                    continue
                answer = gemma_chat(
                    [{"role": "user", "content": GEN_PROMPT.format(context=context, question=s["query"])}],
                    max_tokens=256,
                )
                # 第二跳：抽最小答案片段做 CMRC 精确比对（em_x/f1_x）；抽取失败回退原答案
                answer_x = extract_span(s["query"], answer) or answer
                faith, rel = judge_scores(context, s["query"], answer)
                rows.append(dict(
                    id=s["id"], recall=recall, em=em_score(answer, s["answer_points"]),
                    f1=round(char_f1(answer, s["answer_points"]), 4),
                    em_x=em_score(answer_x, s["answer_points"]),
                    f1_x=round(char_f1(answer_x, s["answer_points"]), 4),
                    answer_x=answer_x[:120],
                    faith=round(faith, 3) if faith is not None else None,
                    rel=round(rel, 3) if rel is not None else None,
                    answer=answer[:200], ids=ids, lat=round(time.time() - t0, 2),
                ))
            except Exception as exc:  # noqa: BLE001
                print(f"  [{name}] {s['id']} ERROR: {exc}", flush=True)
                rows.append(dict(id=s["id"], recall=0.0, em=0.0, f1=0.0, em_x=0.0, f1_x=0.0,
                                 faith=None, rel=None, answer="", ids=[], note=f"error:{exc}"))
            if len(rows) % 10 == 0:
                print(f"  [{name}] {len(rows)}/{len(samples)}...", flush=True)

        def _avg(key):
            vals = [r[key] for r in rows if r.get(key) is not None]
            return round(sum(vals) / len(vals), 4) if vals else None

        summary = dict(
            name=name, n=len(rows), recall=_avg("recall"), em=_avg("em"), f1=_avg("f1"),
            em_x=_avg("em_x"), f1_x=_avg("f1_x"),
            faithfulness=_avg("faith"), answer_relevancy=_avg("rel"),
            total_s=round(time.time() - t_cfg, 1),
        )
        all_rows[name] = dict(summary=summary, rows=rows)
        print(f"[{name}] {json.dumps(summary, ensure_ascii=False)}", flush=True)

    out = ROOT / "eval_tmp" / "generation_cmrc_results.json"
    out.write_text(json.dumps(all_rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"结果已保存: {out}", flush=True)


if __name__ == "__main__":
    main()
