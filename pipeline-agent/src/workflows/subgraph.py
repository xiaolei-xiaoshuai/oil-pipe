"""
Plan-and-Execute 子图。
仅在 plan_complex_task 工具被调用时进入。
"""

from __future__ import annotations

import json
import time
from threading import Lock
from typing import Any, Dict, Optional

from langgraph.graph import END, StateGraph
from langgraph.types import Command

from src.models.state import AgentState, create_initial_state
from src.observability import create_tracer
from src.utils import generate_session_id, generate_trace_id, logger

from .checkpointer import get_checkpointer

# request_id → thread_id 持久化映射（Redis），支持跨进程 / 重启后恢复
_THREAD_MAP_PREFIX = "subgraph:thread_map:"
_THREAD_MAP_TTL_SECONDS = 3600  # 1h，略长于 _PENDING_TTL_SECONDS(30min) 以兜底


def _redis_thread_map_key(request_id: str) -> str:
    return f"{_THREAD_MAP_PREFIX}{request_id}"


def _persist_thread_mapping(request_id: str, thread_id: str) -> None:
    """把 request_id → thread_id 映射写入 Redis，供重启 / 多 worker 后回退查找。"""
    try:
        from src.config import get_redis

        redis_client = get_redis()
        redis_client.setex(
            _redis_thread_map_key(request_id),
            _THREAD_MAP_TTL_SECONDS,
            thread_id,
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("Failed to persist thread mapping to Redis: {}", exc)


def _lookup_thread_mapping(request_id: str) -> Optional[str]:
    """查找 request_id → thread_id 映射，优先内存，回退 Redis。

    注意：内存 dict 在模块加载后定义（见下方 _thread_mapping 声明），
    这里用延迟访问避免前向引用问题。
    """
    # 内存层
    if "_thread_mapping" in globals():
        with _thread_mapping_lock:
            in_memory = _thread_mapping.get(request_id)
        if in_memory:
            return in_memory
    # Redis 回退
    try:
        from src.config import get_redis

        redis_client = get_redis()
        raw = redis_client.get(_redis_thread_map_key(request_id))
        if raw:
            return raw.decode("utf-8") if isinstance(raw, bytes) else raw
    except Exception as exc:  # noqa: BLE001
        logger.debug("Failed to lookup thread mapping from Redis: {}", exc)
    return None


def _remove_thread_mapping(request_id: str) -> None:
    """任务完成后清理映射（内存 + Redis）。"""
    global _thread_mapping
    with _thread_mapping_lock:
        _thread_mapping.pop(request_id, None)
    try:
        from src.config import get_redis

        get_redis().delete(_redis_thread_map_key(request_id))
    except Exception:  # noqa: BLE001
        pass

from .edges import route_after_hitl, route_after_reflexion, route_after_step, route_to_agent
from .nodes import (
    calc_agent_node,
    data_agent_node,
    executor_node,
    graph_agent_node,
    hitl_check_node,
    knowledge_agent_node,
    planner_node,
    reflexion_node,
    step_evaluator_node,
    synthesizer_node,
)


def _create_plan_execute_subgraph():
    """构建 Plan-and-Execute 子图。"""

    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("data_agent", data_agent_node)
    graph.add_node("calc_agent", calc_agent_node)
    graph.add_node("knowledge_agent", knowledge_agent_node)
    graph.add_node("graph_agent", graph_agent_node)
    graph.add_node("step_evaluator", step_evaluator_node)
    graph.add_node("reflexion", reflexion_node)
    graph.add_node("hitl_check", hitl_check_node)
    graph.add_node("synthesizer", synthesizer_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "executor")

    graph.add_conditional_edges(
      "executor",
      route_to_agent,
      {
        "data_agent": "data_agent",
        "calc_agent": "calc_agent",
        "knowledge_agent": "knowledge_agent",
        "graph_agent": "graph_agent",
        "synthesizer": "synthesizer",
      },
    )

    for node in ["data_agent", "calc_agent", "knowledge_agent", "graph_agent"]:
        graph.add_edge(node, "step_evaluator")

    graph.add_conditional_edges(
        "step_evaluator",
        route_after_step,
        {"reflexion": "reflexion", "hitl_check": "hitl_check", "synthesizer": "synthesizer"},
    )

    graph.add_conditional_edges(
        "reflexion",
        route_after_reflexion,
        {"executor": "executor", "planner": "planner", "synthesizer": "synthesizer"},
    )

    graph.add_conditional_edges(
        "hitl_check",
        route_after_hitl,
        {"executor": "executor", "planner": "planner", "synthesizer": "synthesizer"},
    )

    graph.add_edge("synthesizer", END)
    # 与主图共享同一个 checkpointer 实例（thread_id 命名规范隔离），
    # 支持进程重启后从 Redis checkpoint 恢复 HITL 中断状态。
    return graph.compile(checkpointer=get_checkpointer())


_subgraph_app = None
_pending_subgraph_runs: Dict[str, Dict[str, Any]] = {}
_pending_lock = Lock()
_PENDING_TTL_SECONDS = 1800


def _get_subgraph():
    global _subgraph_app
    if _subgraph_app is None:
        _subgraph_app = _create_plan_execute_subgraph()
    return _subgraph_app


def _cleanup_pending_runs(now: float):
    expired = [
        request_id
        for request_id, info in _pending_subgraph_runs.items()
        if now - float(info.get("updated_at", 0.0)) > _PENDING_TTL_SECONDS
    ]
    for request_id in expired:
        _pending_subgraph_runs.pop(request_id, None)


def _cache_pending_run(request_id: str, app, config: dict):
    if not request_id:
        return
    with _pending_lock:
        now = time.time()
        _cleanup_pending_runs(now)
        _pending_subgraph_runs[request_id] = {
            "app": app,
            "config": config,
            "updated_at": now,
        }


def _take_pending_run(request_id: str) -> Optional[Dict[str, Any]]:
    if not request_id:
        return None
    with _pending_lock:
        now = time.time()
        _cleanup_pending_runs(now)
        return _pending_subgraph_runs.pop(request_id, None)


def _subgraph_thread_id(session_id: str) -> str:
    """子图 thread_id 命名规范：与主图（直接用 session_id）隔离。"""
    return f"subgraph:{session_id}"


def run_plan_execute(task_description: str) -> str:
    """Plan-and-Execute 子图入口。

    thread_id 使用 subgraph:{session_id} 前缀，与主图隔离。
    HITL 中断时，pending run 同时缓存到内存（快速路径）和 checkpointer（持久化路径），
    进程重启后 resume_plan_execute 可从 checkpointer 恢复。
    """

    session_id = generate_session_id()
    trace_id = generate_trace_id()
    create_tracer(trace_id)

    initial_state = create_initial_state(
        user_input=task_description,
        session_id=session_id,
        max_iterations=10,
        max_retries_per_step=2,
        trace_id=trace_id,
    )

    thread_id = _subgraph_thread_id(session_id)
    config = {"configurable": {"thread_id": thread_id}}
    app = _get_subgraph()

    try:
        result = app.invoke(initial_state, config=config)

        state_snapshot = app.get_state(config)
        if state_snapshot and state_snapshot.next:
            hitl_data = _extract_interrupt_value(app, config)
            if hitl_data:
                request_id = str(hitl_data.get("request_id", "")).strip()
                if request_id:
                    # 内存快速路径（进程内）+ checkpointer 持久化（跨进程）
                    _cache_pending_run(request_id, app, config)
                    # 同时记录 request_id → thread_id 映射到内存，供 resume 回退使用
                    _record_thread_mapping(request_id, thread_id)
                return f"[HITL_WAITING]{json.dumps(hitl_data, ensure_ascii=False)}"

        final_response = result.get("final_response", "")
        if final_response:
            return final_response
        return "复杂任务执行完成，但未生成最终回复。"

    except Exception as exc:  # noqa: BLE001
        logger.error("Plan-Execute subgraph failed: %s", exc)
        return f"复杂任务执行失败: {exc}"


# request_id → thread_id 映射（内存层，Redis 持久化见 _persist_thread_mapping）
_thread_mapping: Dict[str, str] = {}
_thread_mapping_lock = Lock()


def _record_thread_mapping(request_id: str, thread_id: str) -> None:
    """同时写内存和 Redis，保证进程重启后仍可查找。"""
    with _thread_mapping_lock:
        _thread_mapping[request_id] = thread_id
    _persist_thread_mapping(request_id, thread_id)


def resume_plan_execute(request_id: str, user_choice: dict) -> Dict[str, Any]:
    """根据 request_id 恢复被中断的 Plan-and-Execute 子图。

    恢复策略（双保险）：
      1. 内存 _pending_subgraph_runs（快速路径，进程内）
      2. checkpointer 持久化路径（跨进程 / 重启后）：
         从 _thread_mapping 或 checkpointer 里查 thread_id，
         用 thread_id 构建 config，调 app.invoke(Command(resume=...), config)
    """

    # 快速路径：内存缓存
    pending = _take_pending_run(request_id)
    if pending:
        app = pending["app"]
        config = pending["config"]
        return _do_resume(app, config, user_choice, request_id)

    # 持久化路径：从 checkpointer 恢复（进程重启 / 多 worker）
    app = _get_subgraph()
    thread_id = _lookup_thread_mapping(request_id)
    if thread_id is None:
        # 内存 + Redis 映射都查不到（超出 TTL 或 Redis 不可用）
        return {
            "status": "not_found",
            "error": (
                f"未找到 request_id={request_id} 对应的待恢复子图状态"
                "（内存缓存与 Redis 映射均已过期）。"
            ),
        }

    config = {"configurable": {"thread_id": thread_id}}
    return _do_resume(app, config, user_choice, request_id)


def _do_resume(app, config: dict, user_choice: dict, request_id: str) -> Dict[str, Any]:
    """执行恢复调用，处理 HITL 再次等待的情况。"""
    try:
        result = app.invoke(Command(resume=user_choice), config=config)

        state_snapshot = app.get_state(config)
        if state_snapshot and state_snapshot.next:
            hitl_data = _extract_interrupt_value(app, config)
            if hitl_data:
                next_request_id = str(hitl_data.get("request_id", "")).strip()
                if next_request_id:
                    _cache_pending_run(next_request_id, app, config)
                    _record_thread_mapping(next_request_id, config["configurable"]["thread_id"])
                return {"status": "hitl_waiting", "hitl_data": hitl_data}

        final_response = result.get("final_response", "")
        if not final_response:
            final_response = "复杂任务执行完成，但未生成最终回复。"
        _remove_thread_mapping(request_id)
        return {"status": "completed", "response": final_response}

    except Exception as exc:  # noqa: BLE001
        logger.error("Plan-Execute resume failed: %s", exc)
        return {"status": "error", "error": str(exc)}


def _extract_interrupt_value(app, config: dict):
    """从子图状态快照中提取 interrupt() 传入的 HITL 请求数据。"""

    try:
        state_snapshot = app.get_state(config)
        if not state_snapshot or not state_snapshot.next:
            return None
        for task in getattr(state_snapshot, "tasks", []):
            for intr in getattr(task, "interrupts", []):
                value = getattr(intr, "value", None)
                if value is not None:
                    return value
    except Exception as exc:  # noqa: BLE001
        logger.debug("Failed to extract interrupt value: %s", exc)
    return None
