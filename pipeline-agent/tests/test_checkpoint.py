"""LangGraph Checkpoint 功能测试。

覆盖：
  - RedisSaver 序列化/反序列化 round-trip
  - get_state_history（状态历史）
  - update_state fork（状态回退）
  - 跨进程读取（模拟重启）
  - HITL 中断 + 恢复（interrupt + Command(resume)）

不依赖外部 LLM / Milvus / MySQL，只需本地 Redis。
"""

from __future__ import annotations

import os
import uuid
from typing import Any, Dict, Optional

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, MessagesState, START, StateGraph

# 确保 CHECKPOINT_BACKEND=redis 生效（测试用）
os.environ["CHECKPOINT_BACKEND"] = "redis"

from src.config import get_redis, settings  # noqa: E402
from src.workflows.checkpointer import RedisSaver, get_checkpointer  # noqa: E402


# ═══════════════════════════════════════════════════════════════
# 辅助
# ═══════════════════════════════════════════════════════════════


def _make_saver(**kwargs: Any) -> RedisSaver:
    return RedisSaver(get_redis(), **kwargs)


def _new_thread_id() -> str:
    return f"test-{uuid.uuid4().hex[:10]}"


def _build_echo_graph(checkpointer: Any) -> Any:
    def agent_node(state: MessagesState) -> Dict[str, Any]:
        return {"messages": [AIMessage(content=f"echo:{state['messages'][-1].content}")]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_edge(START, "agent")
    graph.add_edge("agent", END)
    return graph.compile(checkpointer=checkpointer)


# ═══════════════════════════════════════════════════════════════
# 测试
# ═══════════════════════════════════════════════════════════════


def test_redis_saver_roundtrip_put_get() -> None:
    """put → get_tuple round-trip：消息能完整读回。"""
    saver = _make_saver(pending_ttl_seconds=60)
    thread_id = _new_thread_id()
    app = _build_echo_graph(saver)
    config = {"configurable": {"thread_id": thread_id}}

    app.invoke({"messages": [HumanMessage(content="hello")]}, config=config)

    state = app.get_state(config)
    assert state is not None, "get_state returned None"
    msgs = state.values.get("messages", [])
    assert len(msgs) >= 2, f"expected >=2 messages, got {len(msgs)}"
    # 最后一条是 agent 的 echo 回复
    assert msgs[-1].content.startswith("echo:"), f"unexpected last msg: {msgs[-1].content}"

    # 清理
    saver.delete_thread(thread_id)


def test_redis_saver_get_state_history() -> None:
    """get_state_history 返回多个 checkpoint（newest first）。"""
    saver = _make_saver(pending_ttl_seconds=60)
    thread_id = _new_thread_id()
    app = _build_echo_graph(saver)
    config = {"configurable": {"thread_id": thread_id}}

    app.invoke({"messages": [HumanMessage(content="hi")]}, config=config)

    history = list(app.get_state_history(config))
    assert len(history) >= 2, f"expected >=2 checkpoints, got {len(history)}"
    # newest first：第一个 checkpoint 的 step 最大
    steps = [snap.metadata.get("step", -1) for snap in history]
    assert steps == sorted(steps, reverse=True), f"not newest-first: {steps}"

    saver.delete_thread(thread_id)


def test_redis_saver_time_travel_replay() -> None:
    """从历史 checkpoint replay：invoke(None, config) 从断点继续。"""
    saver = _make_saver(pending_ttl_seconds=60)
    thread_id = _new_thread_id()
    app = _build_echo_graph(saver)
    config = {"configurable": {"thread_id": thread_id}}

    app.invoke({"messages": [HumanMessage(content="step1")]}, config=config)
    history = list(app.get_state_history(config))
    assert len(history) >= 2

    # 从中间 checkpoint replay（该点 next 非空或有后续）
    # 取倒数第二个（即 step=0，next=('agent',) 那个）
    target = history[1] if len(history) >= 2 else history[0]
    replay_result = app.invoke(None, target.config)
    assert replay_result is not None
    msgs = replay_result.get("messages", [])
    assert len(msgs) >= 1

    saver.delete_thread(thread_id)


def test_redis_saver_update_state_fork() -> None:
    """update_state 在指定 checkpoint 上创建 fork，原历史保留。

    LangGraph 里 update_state 产生的 checkpoint source="update"（不是 "fork"）；
    "fork" 标记用于 LangGraph Platform 的 copy_thread 等场景。
    验证：update_state 后 history 里多出一个 source="update" 的 checkpoint，
    且原 checkpoint 链完整保留（fork 不破坏历史）。
    """
    saver = _make_saver(pending_ttl_seconds=60)
    thread_id = _new_thread_id()
    app = _build_echo_graph(saver)
    config = {"configurable": {"thread_id": thread_id}}

    app.invoke({"messages": [HumanMessage(content="original")]}, config=config)
    history_before = list(app.get_state_history(config))
    assert len(history_before) >= 2

    target = history_before[1]  # 中间的 checkpoint
    fork_config = app.update_state(target.config, {"messages": [AIMessage(content="forked")]})
    assert fork_config is not None
    new_ckpt_id = fork_config["configurable"]["checkpoint_id"]
    assert new_ckpt_id, "fork_config missing checkpoint_id"
    # 新 checkpoint id 不能等于原 checkpoint id（是新建的）
    assert new_ckpt_id != target.config["configurable"]["checkpoint_id"], "fork should create a new checkpoint"

    # update_state 后 history 应该多出一个 source=update 的 checkpoint
    history_after = list(app.get_state_history(config))
    updated = [s for s in history_after if s.metadata.get("source") == "update"]
    assert len(updated) >= 1, f"expected an update checkpoint, got sources={[s.metadata.get('source') for s in history_after]}"

    # 原历史保留（fork 是分支，不覆盖）：原 checkpoint 仍可在 history 里找到
    original_ckpt_id = target.config["configurable"]["checkpoint_id"]
    all_ckpt_ids = [s.config["configurable"]["checkpoint_id"] for s in history_after]
    assert original_ckpt_id in all_ckpt_ids, "original checkpoint should still be in history after fork"

    saver.delete_thread(thread_id)


def test_redis_saver_cross_process_read() -> None:
    """模拟进程重启：新 saver 实例（新 app）能读回旧 saver 写入的 checkpoint。"""
    thread_id = _new_thread_id()

    # 进程 A：写入
    saver_a = _make_saver(pending_ttl_seconds=60)
    app_a = _build_echo_graph(saver_a)
    config = {"configurable": {"thread_id": thread_id}}
    app_a.invoke({"messages": [HumanMessage(content="from-A")]}, config=config)

    # 进程 B：全新 saver + app（模拟重启），读回
    saver_b = _make_saver(pending_ttl_seconds=60)
    app_b = _build_echo_graph(saver_b)
    state_b = app_b.get_state(config)
    assert state_b is not None, "cross-process get_state returned None"
    msgs = state_b.values.get("messages", [])
    assert len(msgs) >= 2, f"cross-process: expected >=2 msgs, got {len(msgs)}"
    # agent 的 echo 回复在
    assert any(m.content.startswith("echo:") for m in msgs if hasattr(m, "content"))

    # 清理
    saver_b.delete_thread(thread_id)


def test_redis_saver_max_history_pruning() -> None:
    """超过 max_history 后自动裁剪最旧的 checkpoint。"""
    saver = _make_saver(pending_ttl_seconds=60, max_history=3)
    thread_id = _new_thread_id()
    app = _build_echo_graph(saver)
    config = {"configurable": {"thread_id": thread_id}}

    # 连续 invoke 5 次（每次 2 个新 checkpoint：input + loop）
    for i in range(5):
        app.invoke({"messages": [HumanMessage(content=f"round-{i}")]}, config=config)

    history = list(app.get_state_history(config))
    # max_history=3，但每次 invoke 追加，LTRIM 保留最新 3 个
    # 实际保留数量 ≤ 3（同一线程同一 ns）
    assert len(history) <= 3, f"expected <=3 checkpoints after pruning, got {len(history)}"

    saver.delete_thread(thread_id)


def test_checkpointer_factory_returns_redis() -> None:
    """get_checkpointer() 在 CHECKPOINT_BACKEND=redis 时返回 RedisSaver。"""
    # 重置单例
    import src.workflows.checkpointer as cp_module
    cp_module._checkpointer_instance = None

    assert settings.CHECKPOINT_BACKEND == "redis", f"expected redis, got {settings.CHECKPOINT_BACKEND}"
    instance = get_checkpointer()
    assert isinstance(instance, RedisSaver), f"expected RedisSaver, got {type(instance)}"

    # 清理测试数据（工厂创建的 saver 可能写了 key）
    cp_module._checkpointer_instance = None


def test_hitl_interrupt_and_resume() -> None:
    """interrupt() 中断后，Command(resume=...) 恢复执行。

    验证：
    1. interrupt 暂停图，checkpoint 里 next 非空（hitl 节点待恢复）
    2. resume 后图继续执行到 END
    3. 整个过程 checkpoint 持久化在 Redis（跨 saver 实例可读）

    注意：
    - resume 时 interrupt 调用点所在节点会**重新执行**（从 interrupt 行重入，
      拿到 resume 值后继续），因此 calls 序列里 hitl 可能出现两次，这是 LangGraph 预期行为。
    - Command(resume="option_1") 的 resume 值通过 interrupt() 的返回值传回节点，
      节点自己决定怎么用（这里把 chosen 写进 messages 供下游读取）。
    """
    from langgraph.types import Command, interrupt

    saver = _make_saver(pending_ttl_seconds=60)
    thread_id = _new_thread_id()

    calls: list[str] = []

    def node_a(state: MessagesState) -> Dict[str, Any]:
        calls.append("a")
        return {}

    def node_hitl(state: MessagesState) -> Dict[str, Any]:
        calls.append("hitl")
        # 暂停，等待外部输入；resume 时本节点从 interrupt 行重新执行
        user_choice = interrupt({"question": "which option?"})
        # resume 值从 interrupt() 返回值拿回，写进 messages 供下游 b 节点读取
        return {"messages": [AIMessage(content=f"chosen:{user_choice}")]}

    def node_b(state: MessagesState) -> Dict[str, Any]:
        calls.append("b")
        # 从 messages 里读 chosen（hitl 节点写入的）
        chosen = ""
        for m in reversed(state.get("messages", [])):
            if hasattr(m, "content") and m.content.startswith("chosen:"):
                chosen = m.content[len("chosen:"):]
                break
        return {"messages": [AIMessage(content=f"b ran, chosen={chosen}")]}

    graph = StateGraph(MessagesState)
    graph.add_node("a", node_a)
    graph.add_node("hitl", node_hitl)
    graph.add_node("b", node_b)
    graph.add_edge(START, "a")
    graph.add_edge("a", "hitl")
    graph.add_edge("hitl", "b")
    graph.add_edge("b", END)
    app = graph.compile(checkpointer=saver)

    config = {"configurable": {"thread_id": thread_id}}

    # 第一次 invoke：跑到 hitl 节点，interrupt 暂停
    result1 = app.invoke({"messages": [HumanMessage(content="go")]}, config=config)
    assert calls == ["a", "hitl"], f"expected calls=[a, hitl], got {calls}"

    # 验证 checkpoint 里有 pending interrupt（next 指向待恢复的 hitl 节点）
    state = app.get_state(config)
    assert state is not None
    assert len(state.next) > 0, f"expected pending next nodes, got {state.next}"
    assert "hitl" in state.next, f"hitl should be pending, got {state.next}"

    # 第二次：用 Command(resume=...) 恢复；hitl 节点从 interrupt 行重新执行
    result2 = app.invoke(Command(resume="option_1"), config=config)
    # a 不重跑，hitl 重跑（拿 resume 值），b 首跑
    assert calls == ["a", "hitl", "hitl", "b"], f"expected [a, hitl, hitl, b], got {calls}"
    # b 节点从 messages 里读到 hitl 写入的 chosen=option_1
    final_state = app.get_state(config)
    msgs = final_state.values.get("messages", []) if final_state else []
    assert any("chosen=option_1" in str(m.content) for m in msgs if hasattr(m, "content")), (
        f"expected chosen=option_1 in messages, got {msgs}"
    )

    saver.delete_thread(thread_id)


def test_hitl_cross_process_resume() -> None:
    """HITL 中断后，用新 saver 实例（模拟重启）恢复执行。

    注意：
    - resume 时 interrupt 节点会重新执行（从 interrupt 行重入，拿 resume 值后继续），
      因此 calls 里 hitl 出现两次是 LangGraph 预期行为。
    - Command(resume="yes") 的 resume 值通过 interrupt() 的返回值传回节点，
      节点自己决定怎么用（这里把 chosen 写进 messages）。
    """
    from langgraph.types import Command, interrupt

    thread_id = _new_thread_id()
    calls: list[str] = []

    def node_hitl(state: MessagesState) -> Dict[str, Any]:
        calls.append("hitl")
        user_choice = interrupt({"q": "?"})
        # resume 值从 interrupt() 返回值拿回，写入 messages
        return {"messages": [AIMessage(content=f"chosen:{user_choice}")]}

    def node_end(state: MessagesState) -> Dict[str, Any]:
        calls.append("end")
        return {}

    graph = StateGraph(MessagesState)
    graph.add_node("hitl", node_hitl)
    graph.add_node("end", node_end)
    graph.add_edge(START, "hitl")
    graph.add_edge("hitl", "end")
    graph.add_edge("end", END)

    # 进程 A：interrupt 暂停
    saver_a = _make_saver(pending_ttl_seconds=60)
    app_a = graph.compile(checkpointer=saver_a)
    config = {"configurable": {"thread_id": thread_id}}
    app_a.invoke({"messages": [HumanMessage(content="start")]}, config=config)
    assert calls == ["hitl"], f"expected [hitl], got {calls}"
    snap_a = app_a.get_state(config)
    assert len(snap_a.next) > 0, "interrupt should leave pending next nodes"

    # 进程 B：新 saver，resume 恢复（hitl 从 interrupt 行重跑，end 首跑）
    saver_b = _make_saver(pending_ttl_seconds=60)
    app_b = graph.compile(checkpointer=saver_b)
    app_b.invoke(Command(resume="yes"), config=config)
    assert calls == ["hitl", "hitl", "end"], f"expected [hitl, hitl, end], got {calls}"
    # resume 值通过 interrupt() 返回值传回，节点写进了 messages
    final_state = app_b.get_state(config)
    msgs = final_state.values.get("messages", []) if final_state else []
    assert any("chosen:yes" in str(m.content) for m in msgs if hasattr(m, "content")), (
        f"expected chosen:yes in messages, got {msgs}"
    )

    saver_b.delete_thread(thread_id)
