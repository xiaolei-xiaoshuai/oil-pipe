"""检索优化勾选项（用户自选 / 模型推荐）单元测试。

覆盖：6 项默认值、白名单校验、单次查询级覆盖不改全局状态、
推荐规则、rerank 单次禁用，以及不传参时行为不变。
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.api.routes.knowledge import AutoRouteResponse, SearchRequest
from src.rag.reranker import Reranker
from src.rag.retrieval_options import (
    OPTION_LABELS,
    default_options,
    describe_options,
    merge_pluggable,
    normalize_options,
    recommend_options,
)
from src.config import rag_config, settings


def test_default_options_matches_real_config():
    opts = default_options()
    assert set(opts) == set(OPTION_LABELS)
    assert opts["rerank"] is bool(getattr(settings, "RAG_USE_RERANKING", True))
    plug = rag_config.pluggable
    assert opts["graph"] is bool(plug.get("graph_community", True) and plug.get("graph_edge_vectors", True))
    assert opts["refine"] is bool(plug.get("question_refine", False))
    assert opts["multi"] is bool(plug.get("multi_query", False))
    assert opts["decompose"] is bool(plug.get("decompose", False))
    assert opts["hyde"] is bool(plug.get("hyde", False))


def test_normalize_options_noop_on_invalid():
    assert normalize_options(None) is None
    assert normalize_options({}) is None
    assert normalize_options("multi") is None
    assert normalize_options({"unknown_key": True}) is None
    assert normalize_options({"multi": "true", "rerank": 1}) is None


def test_normalize_options_whitelist():
    raw = {"rerank": False, "multi": True, "unknown": True, "graph": "yes"}
    assert normalize_options(raw) == {"rerank": False, "multi": True}


def test_merge_pluggable_does_not_mutate_global():
    before = dict(rag_config.pluggable)
    merged = merge_pluggable({"multi": True, "graph": False, "refine": False})
    assert merged["multi_query"] is True
    assert merged["graph_community"] is False
    assert merged["graph_edge_vectors"] is False
    assert merged["question_refine"] is False
    assert dict(rag_config.pluggable) == before  # 全局状态未被修改
    assert merge_pluggable(None) == before  # 不传参时完全等价


def test_recommend_options_rules():
    simple = recommend_options("离心泵机械密封泄漏怎么修？", route="fault_cause")
    assert simple["options"]["rerank"] is True
    assert simple["options"]["graph"] is True
    assert simple["options"]["multi"] is False
    assert simple["options"]["hyde"] is False
    assert simple["reason"]

    complex_q = recommend_options("泵站出口压力持续下降的原因有哪些？分步怎么处置？", route="retrieve")
    assert complex_q["options"]["decompose"] is True
    assert complex_q["options"]["multi"] is False

    formula = recommend_options("雷诺数与沿程摩阻系数怎么计算？")
    assert formula["options"]["decompose"] is False
    assert "向量模型" in formula["reason"]

    standard = recommend_options("泵站出口压力允许偏差是多少？有哪些规范要求？")
    assert standard["options"]["decompose"] is False
    assert standard["options"]["multi"] is False
    assert "规范" in standard["reason"]


def test_describe_options_chinese_labels():
    desc = describe_options({"rerank": False, "graph": True})
    assert desc == {"强重排": "关", "图 RAG": "开"}


def test_rerank_single_call_disable():
    """enabled=False 时跳过模型加载，直接按原分数返回（不改 self.enabled）。"""
    r = Reranker.__new__(Reranker)
    r.enabled = True
    r.threshold = 0.5
    r.model_name = "test"
    r._model = None
    r._tokenizer = None

    item = MagicMock()
    item.content = "机封泄漏处置"
    item.full_text = "机封泄漏处置"
    item.score = 0.9
    item.chunk_id = "c1"
    item.doc_id = "d1"
    item.doc_title = "G-E1"
    item.source = "hybrid"
    item.category = "cases"

    with patch.object(r, "_load_model") as load_model:
        out = r.rerank("机封泄漏", [item], top_k=1, enabled=False)
        load_model.assert_not_called()
    assert len(out) == 1
    assert r.enabled is True  # 单例状态未被污染


def test_api_contracts_carry_retrieval_options():
    req = SearchRequest(query="机封泄漏", retrieval_options={"rerank": False, "graph": True})
    assert req.retrieval_options == {"rerank": False, "graph": True}
    assert SearchRequest(query="机封泄漏").retrieval_options is None
    resp = AutoRouteResponse(
        route="default",
        reason="fallback",
        recommended_options=default_options(),
        option_reason="推荐理由",
    )
    assert resp.recommended_options == default_options()
    assert resp.option_reason == "推荐理由"


def test_auto_route_search_returns_recommendation(monkeypatch):
    from src.agents.knowledge_agent import get_knowledge_agent

    agent = get_knowledge_agent()
    monkeypatch.setattr(agent, "auto_route", lambda _q: None)
    monkeypatch.setattr(agent, "search_knowledge", lambda _q, top_k=5: [])
    out = agent.auto_route_search("泵站出口压力持续下降的原因有哪些？分步怎么处置？")
    assert out["route"] == "default"
    assert "recommended_options" in out
    assert out["recommended_options"]["rerank"] is True
    assert out["recommended_options"]["decompose"] is True
    assert out["option_reason"]


def test_auto_route_parses_markdown_fenced_json(monkeypatch):
    """本地 Gemma 4 会把 JSON 包在 ```json ... ``` 里，必须剥围栏后再解析。"""
    import src.agents.knowledge_agent as ka
    import src.llm as llm_mod

    monkeypatch.setattr(ka, "rag_config", MagicMock(pluggable={"auto_route": True}))
    fenced = '```json\n{"query_type": "fault_cause", "reason": "故障排查"}\n```'
    monkeypatch.setattr(llm_mod, "get_llm_client", lambda: MagicMock(complete=lambda *a, **kw: fenced))

    decision = ka.get_knowledge_agent().auto_route("离心泵机械密封泄漏怎么修？")
    assert decision is not None
    assert decision["route"] == "fault_cause"
    assert decision["graph_query_type"] == "fault_cause"
    assert decision["reason"] == "故障排查"


def test_sparse_alignment_from_vector_store(monkeypatch):
    """启动时 BM25 优先按向量库 chunk 对齐，向量库为空则回退文件重建。"""
    from src.rag import pipeline as pipeline_mod
    from src.rag import vector_store as vs_mod

    p = pipeline_mod.RAGPipeline.__new__(pipeline_mod.RAGPipeline)
    p.retriever = MagicMock()
    p.retriever._sparse_corpus_built = False
    p._read_sparse_revision = lambda _path: "rev-1"
    p.refresh_sparse_index = MagicMock(return_value=332)

    fake_chunks = [{"chunk_id": f"c{i}", "doc_id": "d1", "content": "文本"} for i in range(5)]
    monkeypatch.setattr(
        vs_mod, "get_vector_store", lambda: MagicMock(list_chunks=lambda: fake_chunks)
    )
    aligned = p._refresh_sparse_from_vector_store()
    assert aligned == 5
    p.retriever.build_sparse_index.assert_called_once_with(fake_chunks)
    assert p._last_sparse_revision == "rev-1"

    p.retriever.build_sparse_index.reset_mock()
    monkeypatch.setattr(
        vs_mod, "get_vector_store", lambda: MagicMock(list_chunks=lambda: [])
    )
    assert p._refresh_sparse_from_vector_store() is None
    p.retriever.build_sparse_index.assert_not_called()
    assert p.ensure_retriever_ready() == 332
    p.refresh_sparse_index.assert_called_once()


def test_build_sources_diversify_by_doc(monkeypatch):
    """最终 sources 每篇文档只保留得分最高的一块；开关关时回退旧去重口径。"""
    from src.rag import pipeline as pipeline_mod

    def rr(doc_id, chunk_id, score):
        return MagicMock(
            doc_id=doc_id, chunk_id=chunk_id, doc_title="标题", source="hybrid",
            category="cases", final_score=score, full_text="正文", content="正文",
        )

    p = pipeline_mod.RAGPipeline.__new__(pipeline_mod.RAGPipeline)
    rows = [rr("d1", "c1", 0.9), rr("d1", "c2", 0.8), rr("d2", "c3", 0.7)]

    monkeypatch.setattr(pipeline_mod.settings, "RAG_DIVERSIFY_BY_DOC", True, raising=False)
    out = p._build_sources(rows)
    assert [x["doc_id"] for x in out] == ["d1", "d2"]
    assert out[0]["score"] == 0.9

    monkeypatch.setattr(pipeline_mod.settings, "RAG_DIVERSIFY_BY_DOC", False, raising=False)
    out_off = p._build_sources(rows)
    assert [x["doc_id"] for x in out_off] == ["d1", "d1", "d2"]


def test_decomposed_route_round_robin_reserves_slots_per_subquestion():
    """子问题分路轮转：每路第 1 名先拿席位，不被单一主题独吞。"""
    from src.rag.pipeline import RAGPipeline
    from src.rag.reranker import RerankResult

    def rr(doc_id, score):
        return RerankResult(
            chunk_id="c-" + doc_id, content="t", full_text="t", doc_id=doc_id,
            doc_title="t", source="hybrid", category="cases",
            original_score=score, rerank_score=score, final_score=score,
        )

    p = RAGPipeline.__new__(RAGPipeline)
    p.retriever = MagicMock()
    p.reranker = MagicMock()
    # 路 1 得分极高但都是同主题；路 2 得分略低但含另一子问题的核心文档
    p.retriever.retrieve.side_effect = [
        [MagicMock()], [MagicMock()],
    ]
    p.reranker.rerank.side_effect = [
        [rr("d1", 0.99), rr("d1b", 0.98)],
        [rr("d2", 0.60), rr("d2b", 0.55)],
    ]
    _cands, ranked = p._run_decomposed_route(
        query="长问题", top_k=4, category_filter=None,
        lanes=["子问题1", "子问题2"], rerank_kwargs={},
    )
    assert [r.doc_id for r in ranked] == ["d1", "d2", "d1b", "d2b"]
    # 各路用本路子问题重排，而不是原长问题
    assert [c.kwargs["query"] for c in p.reranker.rerank.call_args_list] == ["子问题1", "子问题2"]


def test_decomposed_route_adaptive_budget_by_lane_count(monkeypatch):
    """3 个子问题时自适应扩到 3×5=15 席位，不再卡死 top_k=5。"""
    from src.rag import pipeline as pipeline_mod
    from src.rag.pipeline import RAGPipeline
    from src.rag.reranker import RerankResult

    monkeypatch.setattr(pipeline_mod.settings, "RAG_DECOMPOSE_MAX_DOCS", 15, raising=False)
    p = RAGPipeline.__new__(RAGPipeline)
    p.retriever = MagicMock()
    p.reranker = MagicMock()

    def fake_retrieve(query, top_k, category_filter=None):
        return [MagicMock()] * 15

    def make_rr(doc_id):
        return RerankResult(
            chunk_id="c-" + doc_id, content="t", full_text="t", doc_id=doc_id,
            doc_title="t", source="hybrid", category="cases",
            original_score=0.9, rerank_score=0.9, final_score=0.9,
        )

    p.retriever.retrieve.side_effect = fake_retrieve
    p.reranker.rerank.side_effect = lambda query, results, top_k, **kw: [
        make_rr(f"{query}-d{i}") for i in range(top_k)
    ]
    _cands, ranked = p._run_decomposed_route(
        query="长问题", top_k=5, category_filter=None,
        lanes=["子1", "子2", "子3"], rerank_kwargs={},
    )
    assert len(ranked) == 15
    assert [r.doc_id for r in ranked[:3]] == ["子1-d0", "子2-d0", "子3-d0"]
    assert all(c.kwargs["top_k"] == 15 for c in p.reranker.rerank.call_args_list)
