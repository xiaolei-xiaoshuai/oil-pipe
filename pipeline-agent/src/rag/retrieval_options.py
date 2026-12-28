"""检索优化勾选项：用户自选 / 模型推荐 的统一映射与校验。

与前端 6 个勾选项一一对应，全部映射到真实生效的开关（.env / rag_config.pluggable），
不使用 .env 中未接线的死键（RAG_SELF_QUERY / RAG_CONTEXT_COMPRESS）。

设计原则：
- 单次查询级覆盖：normalize_options() 返回 None 时调用方走原路径，行为逐字节一致；
- 白名单校验：未知键、非 dict、非 bool 值一律忽略/丢弃，不阻断检索；
- 推荐只给默认值：recommend_options() 依据问题特征与交接总结实测结论给出一组预勾选，
  用户仍可自由改选。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from src.config import rag_config, settings

# 用户可见的 6 个检索优化项（与 检索优化方案选择-交互演示.html 对齐）
OPTION_LABELS: Dict[str, str] = {
    "rerank": "强重排",
    "graph": "图 RAG",
    "refine": "在线补全（HITL）",
    "multi": "多路查询",
    "decompose": "问题分解",
    "hyde": "HyDE 假想答案",
}

# 勾选项 → rag_config.pluggable 键（rerank / graph 需特殊处理，见 merge_pluggable）
_PLUGGABLE_MAP: Dict[str, str] = {
    "refine": "question_refine",
    "multi": "multi_query",
    "decompose": "decompose",
    "hyde": "hyde",
}


def default_options() -> Dict[str, bool]:
    """读取当前生产配置，返回 6 项默认值。"""
    pluggable = rag_config.pluggable
    return {
        "rerank": bool(getattr(settings, "RAG_USE_RERANKING", True)),
        "graph": bool(
            pluggable.get("graph_community", True)
            and pluggable.get("graph_edge_vectors", True)
        ),
        "refine": bool(pluggable.get("question_refine", False)),
        "multi": bool(pluggable.get("multi_query", False)),
        "decompose": bool(pluggable.get("decompose", False)),
        "hyde": bool(pluggable.get("hyde", False)),
    }


def normalize_options(raw: Optional[Dict[str, Any]]) -> Optional[Dict[str, bool]]:
    """校验单次查询传入的优化项覆盖。

    - None / 空 dict / 非 dict → 返回 None（no-op，调用方走原路径）
    - 仅保留白名单内的布尔项；包含非法值的键被忽略
    - 全部键非法 → 返回 None
    """
    if not isinstance(raw, dict) or not raw:
        return None
    cleaned = {
        key: bool(value)
        for key, value in raw.items()
        if key in OPTION_LABELS and isinstance(value, bool)
    }
    return cleaned or None


def merge_pluggable(
    options: Optional[Dict[str, bool]],
    base: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """把用户勾选项叠加到 pluggable 基线（默认 rag_config.pluggable），不改全局状态。"""
    if base is not None:
        pluggable = dict(base)
    else:
        try:
            pluggable = dict(rag_config.pluggable)
        except Exception:  # noqa: BLE001
            pluggable = {"multi_query": False, "decompose": False}
    if not options:
        return pluggable
    for opt_key, plug_key in _PLUGGABLE_MAP.items():
        if opt_key in options:
            pluggable[plug_key] = options[opt_key]
    if "graph" in options:
        pluggable["graph_community"] = options["graph"]
        pluggable["graph_edge_vectors"] = options["graph"]
    return pluggable


def recommend_options(question: str, route: Optional[str] = None) -> Dict[str, Any]:
    """按问题特征与交接总结实测结论给出推荐组合（仅作预勾选，用户可改）。

    依据：
    - 21 篇知识库 + 实体明确专家级问题下，简单检索 + 强重排 + 图 RAG 为最优解；
      多路/分解/HyDE 在该规模消融实测为负贡献，默认关；
    - 复杂多问（原因 + 处置）可按需打开问题分解；
    - 表格/公式类是向量模型短板，关掉不必要的扩展避免噪声，并给出说明。
    """
    options = default_options()
    options["multi"] = False
    options["hyde"] = False
    options["decompose"] = False
    text = (question or "").strip()
    reason = "当前规模（21 篇、实体明确）下：强重排 + 图 RAG + 5s 在线补全最优，多路/分解/HyDE 消融为负贡献。"

    is_complex = (
        any(marker in text for marker in ["原因", "步骤", "怎么修", "如何处置", "哪些", "分别"])
        and len(text) >= 18
    )
    is_formula = any(marker in text for marker in ["雷诺数", "摩阻", "公式", "计算", "表格"])
    is_standard = any(
        marker in text for marker in ["规范", "标准", "允许偏差", "规定", "规程"]
    )

    if is_formula:
        reason = "表格/公式类瓶颈在向量模型（bge-small-zh 对表格相似度仅 0.016），关闭扩展组件避免噪声；根治需换模型。"
    elif is_standard:
        reason = "规范/标准类问题分类信号明确，强重排 + 图 RAG 即可；分解/多路/HyDE 只会灌噪声。"
    elif is_complex and not is_standard:
        options["decompose"] = True
        reason = "问题含因果/多子问题，打开问题分解分别检索再精排；仍关闭多路与 HyDE 避免灌噪声。"
    elif route in ("fault_cause", "equipment_chain") and not is_standard:
        reason = "已命中图路由（因果/设备链），单路强重排 + 图 RAG 即可；简单问题无需分解。"

    return {"options": options, "reason": reason}


def describe_options(options: Dict[str, bool]) -> Dict[str, str]:
    """返回勾选项的中文说明，便于日志与前端展示。"""
    return {
        OPTION_LABELS[key]: ("开" if value else "关")
        for key, value in options.items()
        if key in OPTION_LABELS
    }
