"""
Checkpoint 工具调用记录提取。

从 LangGraph checkpoint 的 pending_writes 中提取工具调用的输入/输出，
配合 MySQL t_agent_trace_event 表形成双保险：
  - checkpoint pending_writes：可恢复执行
  - MySQL trace 表：可查询历史（只读）

每个 super-step 结束时，LangGraph 自动把该 step 的节点输出写入 pending_writes。
对 ReAct 主图来说，messages channel 的 pending_writes 包含 ToolMessage，
可从中解析出工具名 + 输入 + 输出。
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from src.utils import logger


def _get_workflow_app():
    from src.workflows.graph import get_workflow
    return get_workflow().app


def get_state_history(
    session_id: str,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """获取该线程所有 checkpoint 摘要（newest first）。

    返回结构：
    [
      {
        "checkpoint_id": "...",
        "next": ("node_name", ...),   # 下一步待执行节点（空 = 已完成）
        "created_at": "ISO 8601",
        "step": 3,
        "source": "loop",
        "messages_count": 12,
        "last_message_preview": "...",
      },
      ...
    ]
    """
    app = _get_workflow_app()
    config = {"configurable": {"thread_id": session_id}}
    try:
        snapshots = list(app.get_state_history(config, limit=limit))
    except Exception as exc:  # noqa: BLE001
        logger.warning("get_state_history failed for session={}: {}", session_id, exc)
        return []

    result: List[Dict[str, Any]] = []
    for snap in snapshots:
        messages = snap.values.get("messages", []) if snap.values else []
        last_preview = ""
        if messages:
            last_msg = messages[-1]
            content = getattr(last_msg, "content", str(last_msg))
            last_preview = str(content)[:120]

        next_nodes = list(snap.next) if snap.next else []
        checkpoint_id = snap.config.get("configurable", {}).get("checkpoint_id", "")
        created_at = snap.metadata.get("created_at", "") if snap.metadata else ""

        result.append(
            {
                "checkpoint_id": checkpoint_id,
                "next": next_nodes,
                "created_at": created_at,
                "step": snap.metadata.get("step", -1) if snap.metadata else -1,
                "source": snap.metadata.get("source", "") if snap.metadata else "",
                "messages_count": len(messages),
                "last_message_preview": last_preview,
            }
        )
    return result


def extract_tool_calls(
    session_id: str,
    checkpoint_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """从 checkpoint 的 pending_writes / messages 中提取工具调用记录。

    返回结构：
    [
      {
        "tool": "query_database",
        "args": {"project_id": 1},
        "output_preview": "...",
        "checkpoint_id": "...",
      },
      ...
    ]
    """
    app = _get_workflow_app()
    config: Dict[str, Any] = {"configurable": {"thread_id": session_id}}
    if checkpoint_id:
        config["configurable"]["checkpoint_id"] = checkpoint_id

    try:
        state = app.get_state(config)
    except Exception as exc:  # noqa: BLE001
        logger.warning("extract_tool_calls get_state failed: {}", exc)
        return []

    if not state or not state.values:
        return []

    messages = state.values.get("messages", [])
    tool_calls: List[Dict[str, Any]] = []

    # 从 AIMessage.tool_calls 提取工具调用
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                tool_calls.append(
                    {
                        "tool": tc.get("name", ""),
                        "args": tc.get("args", {}),
                        "call_id": tc.get("id", ""),
                        "checkpoint_id": state.config.get("configurable", {}).get("checkpoint_id", ""),
                    }
                )

    # 从 ToolMessage 提取工具输出
    tool_output_by_call_id: Dict[str, str] = {}
    for msg in messages:
        if isinstance(msg, ToolMessage):
            call_id = getattr(msg, "tool_call_id", "")
            content = getattr(msg, "content", "")
            tool_output_by_call_id[call_id] = str(content)[:500]

    # 把输出填回去
    for tc in tool_calls:
        call_id = tc.get("call_id", "")
        if call_id and call_id in tool_output_by_call_id:
            tc["output_preview"] = tool_output_by_call_id[call_id]

    return tool_calls


def get_tool_call_timeline(
    session_id: str,
) -> List[Dict[str, Any]]:
    """获取该线程完整的工具调用时间线（跨所有 checkpoint）。"""
    app = _get_workflow_app()
    config = {"configurable": {"thread_id": session_id}}

    try:
        snapshots = list(app.get_state_history(config))
    except Exception as exc:  # noqa: BLE001
        logger.warning("get_tool_call_timeline failed: {}", exc)
        return []

    timeline: List[Dict[str, Any]] = []
    seen_call_ids: set = set()

    # 按时间顺序遍历（history 是 newest first，反过来）
    for snap in reversed(snapshots):
        if not snap.values:
            continue
        messages = snap.values.get("messages", [])
        checkpoint_id = snap.config.get("configurable", {}).get("checkpoint_id", "")

        tool_outputs: Dict[str, str] = {}
        for msg in messages:
            if isinstance(msg, ToolMessage):
                tool_outputs[getattr(msg, "tool_call_id", "")] = str(getattr(msg, "content", ""))[:300]

        for msg in messages:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                for tc in msg.tool_calls:
                    call_id = tc.get("id", "")
                    if call_id and call_id in seen_call_ids:
                        continue
                    seen_call_ids.add(call_id)
                    timeline.append(
                        {
                            "tool": tc.get("name", ""),
                            "args": tc.get("args", {}),
                            "call_id": call_id,
                            "output_preview": tool_outputs.get(call_id, ""),
                            "checkpoint_id": checkpoint_id,
                            "step": snap.metadata.get("step", -1) if snap.metadata else -1,
                        }
                    )

    return timeline
