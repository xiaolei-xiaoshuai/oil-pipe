"""
Checkpoint 管理 API 路由。

提供三个端点，暴露 LangGraph 的 Time Travel 和断点续跑能力：

  GET  /api/v1/checkpoint/{session_id}/history
      返回该线程所有 checkpoint 摘要（newest first）

  POST /api/v1/checkpoint/{session_id}/rollback
      在指定 checkpoint 创建新 fork（可选修改 state），返回新 checkpoint_id

  POST /api/v1/checkpoint/{session_id}/resume
      从指定 checkpoint 续跑（input=None，已完成的节点不重跑）

  GET  /api/v1/checkpoint/{session_id}/tool-calls
      提取该线程的完整工具调用时间线（跨所有 checkpoint）
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from src.utils import logger

router = APIRouter(prefix="/checkpoint", tags=["checkpoint"])


# ═══════════════════════════════════════════════════════════════
# 请求/响应模型
# ═══════════════════════════════════════════════════════════════


class CheckpointHistoryItem(BaseModel):
    checkpoint_id: str
    next: List[str] = Field(description="下一步待执行节点（空 = 已完成）")
    created_at: str
    step: int
    source: str
    messages_count: int
    last_message_preview: str


class CheckpointHistoryResponse(BaseModel):
    session_id: str
    checkpoints: List[CheckpointHistoryItem]
    total: int


class RollbackRequest(BaseModel):
    checkpoint_id: str
    values: Optional[Dict[str, Any]] = None
    as_node: Optional[str] = Field(
        default=None,
        description=(
            "可选：把本次状态更新视为某个节点的输出，决定从哪个节点之后继续执行。"
            "不传则由 LangGraph 根据 checkpoint 历史自动推断（推荐）——"
            "这样 next 会指向原节点的后继，实现真正的『从回退点继续』。"
            "传 '__input__' 会让图从头重跑，只在想完全重跑时才用。"
        ),
    )
    description: Optional[str] = None


class RollbackResponse(BaseModel):
    session_id: str
    source_checkpoint_id: str
    fork_checkpoint_id: str
    description: Optional[str]
    next_nodes: List[str] = Field(default_factory=list)
    resumed: bool = False


class ResumeRequest(BaseModel):
    checkpoint_id: Optional[str] = Field(
        default=None,
        description="要恢复的 checkpoint_id；不传则恢复到最新 checkpoint",
    )
    resume_value: Optional[Dict[str, Any]] = Field(
        default=None,
        description="HITL 场景下传入的用户选择；普通断点续跑传 None",
    )


class ResumeResponse(BaseModel):
    session_id: str
    checkpoint_id: Optional[str]
    response: Optional[str]
    intent: Optional[str]
    confidence: float
    tool_calls: List[Dict[str, Any]]
    error: Optional[str] = None


class ToolCallItem(BaseModel):
    tool: str
    args: Dict[str, Any]
    call_id: str
    output_preview: str
    checkpoint_id: str
    step: int


class ToolCallTimelineResponse(BaseModel):
    session_id: str
    tool_calls: List[ToolCallItem]
    total: int


# ═══════════════════════════════════════════════════════════════
# GET /checkpoint/{session_id}/history
# ═══════════════════════════════════════════════════════════════


@router.get("/{session_id}/history", response_model=CheckpointHistoryResponse)
async def get_checkpoint_history(
    session_id: str,
    limit: int = Query(default=50, ge=1, le=500),
) -> CheckpointHistoryResponse:
    """返回该线程所有 checkpoint 摘要（newest first）。"""
    from src.workflows.checkpoint_store import get_state_history

    try:
        items = get_state_history(session_id, limit=limit)
    except Exception as exc:  # noqa: BLE001
        logger.error("get_checkpoint_history failed: {}", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    return CheckpointHistoryResponse(
        session_id=session_id,
        checkpoints=[
            CheckpointHistoryItem(
                checkpoint_id=item["checkpoint_id"],
                next=item.get("next", []),
                created_at=item.get("created_at", ""),
                step=item.get("step", -1),
                source=item.get("source", ""),
                messages_count=item.get("messages_count", 0),
                last_message_preview=item.get("last_message_preview", ""),
            )
            for item in items
        ],
        total=len(items),
    )


# ═══════════════════════════════════════════════════════════════
# POST /checkpoint/{session_id}/rollback
# ═══════════════════════════════════════════════════════════════


@router.post("/{session_id}/rollback", response_model=RollbackResponse)
async def rollback_to_checkpoint(
    session_id: str,
    request: RollbackRequest,
) -> RollbackResponse:
    """在指定 checkpoint 上创建新 fork（可选修改 state）。

    LangGraph 的 update_state 不会"回滚"线程，而是从指定 checkpoint
    创建一个新分支。原始历史完整保留，可多次 fork。

    fork 创建后返回 fork_checkpoint_id，前端可用它调 /resume 续跑。
    """
    from langgraph.types import Command

    from src.workflows.graph import get_workflow
    from src.workflows.checkpoint_store import get_state_history

    workflow = get_workflow()
    app = workflow.app

    # 验证 checkpoint 存在
    history = get_state_history(session_id, limit=100)
    checkpoint_ids = {item["checkpoint_id"] for item in history}
    if request.checkpoint_id not in checkpoint_ids:
        raise HTTPException(
            status_code=404,
            detail=f"checkpoint_id={request.checkpoint_id} 不存在于该线程历史中",
        )

    config = {
        "configurable": {
            "thread_id": session_id,
            "checkpoint_id": request.checkpoint_id,
        }
    }

    try:
        # update_state 创建新 fork checkpoint。
        # 不传 as_node → LangGraph 从 checkpoint 历史自动推断，
        # fork 的 next 指向原节点后继（真正的"从回退点继续"）；
        # 传 as_node → 把更新视为该节点的输出，可控但需调用方了解语义。
        update_kwargs: Dict[str, Any] = {}
        if request.as_node:
            update_kwargs["as_node"] = request.as_node
        new_config = app.update_state(
            config,
            request.values or {},
            **update_kwargs,
        )
        fork_checkpoint_id = new_config["configurable"]["checkpoint_id"]
        # 从 fork checkpoint 读出下一步节点，告诉前端恢复时从哪继续
        fork_state = app.get_state(new_config)
        next_nodes = list(fork_state.next) if fork_state and fork_state.next else []
    except Exception as exc:  # noqa: BLE001
        logger.error("rollback update_state failed: {}", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    return RollbackResponse(
        session_id=session_id,
        source_checkpoint_id=request.checkpoint_id,
        fork_checkpoint_id=fork_checkpoint_id,
        description=request.description,
        next_nodes=next_nodes,
    )


# ═══════════════════════════════════════════════════════════════
# POST /checkpoint/{session_id}/resume
# ═══════════════════════════════════════════════════════════════


@router.post("/{session_id}/resume", response_model=ResumeResponse)
async def resume_from_checkpoint(
    session_id: str,
    request: ResumeRequest,
) -> ResumeResponse:
    """从指定 checkpoint 续跑（input=None，已完成的节点不重跑）。

    - 普通断点续跑：resume_value=None，app.invoke(None, config)
    - HITL 中断恢复：resume_value=用户选择，app.invoke(Command(resume=...), config)

    注意：续跑会重新执行 checkpoint 之后的节点（包括 LLM 调用），
    已完成的节点不会重跑（pending_writes 保护）。
    """
    from langgraph.types import Command

    from src.workflows.graph import get_workflow
    from src.workflows.checkpoint_store import get_state_history

    workflow = get_workflow()
    app = workflow.app

    # 构建 config
    config: Dict[str, Any] = {"configurable": {"thread_id": session_id}}
    if request.checkpoint_id:
        # 验证 checkpoint 存在
        history = get_state_history(session_id, limit=100)
        checkpoint_ids = {item["checkpoint_id"] for item in history}
        if request.checkpoint_id not in checkpoint_ids:
            raise HTTPException(
                status_code=404,
                detail=f"checkpoint_id={request.checkpoint_id} 不存在于该线程历史中",
            )
        config["configurable"]["checkpoint_id"] = request.checkpoint_id

    try:
        if request.resume_value:
            # HITL 中断恢复
            result = await app.ainvoke(
                Command(resume=request.resume_value),
                config=config,
            )
        else:
            # 普通断点续跑（input=None 表示从 checkpoint 恢复，不注入新输入）
            result = await app.ainvoke(None, config=config)

        # 提取最终响应
        messages = result.get("messages", []) if result else []
        final_text = ""
        if messages:
            last = messages[-1]
            final_text = str(getattr(last, "content", ""))

        tool_calls = []
        for msg in messages:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_calls.append(
                        {
                            "tool": tc.get("name", ""),
                            "args": tc.get("args", {}),
                        }
                    )

        # 推断 intent
        intent = "chat"
        tool_names = {tc["tool"] for tc in tool_calls}
        if "plan_complex_task" in tool_names:
            intent = "complex"
        elif tool_names & {"hydraulic_calculation", "run_sensitivity_analysis"}:
            intent = "calculate"
        elif "query_database" in tool_names:
            intent = "query"
        elif tool_names & {
            "search_knowledge_base",
            "query_fault_cause",
            "query_standards",
            "query_equipment_chain",
        }:
            intent = "knowledge"

        return ResumeResponse(
            session_id=session_id,
            checkpoint_id=request.checkpoint_id,
            response=final_text,
            intent=intent,
            confidence=0.85 if tool_calls else 0.95,
            tool_calls=tool_calls,
        )

    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.error("resume_from_checkpoint failed: {}", exc)
        return ResumeResponse(
            session_id=session_id,
            checkpoint_id=request.checkpoint_id,
            response=f"恢复执行失败: {exc}",
            intent="error",
            confidence=0.0,
            tool_calls=[],
            error=str(exc),
        )


# ═══════════════════════════════════════════════════════════════
# GET /checkpoint/{session_id}/tool-calls
# ═══════════════════════════════════════════════════════════════


@router.get("/{session_id}/tool-calls", response_model=ToolCallTimelineResponse)
async def get_tool_call_timeline(
    session_id: str,
) -> ToolCallTimelineResponse:
    """获取该线程完整的工具调用时间线（跨所有 checkpoint）。

    用于长任务的可追溯性：即使任务中断，已完成步骤的工具调用
    记录都保留在 checkpoint 里，可通过此接口查询。
    """
    from src.workflows.checkpoint_store import get_tool_call_timeline

    try:
        items = get_tool_call_timeline(session_id)
    except Exception as exc:  # noqa: BLE001
        logger.error("get_tool_call_timeline failed: {}", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    return ToolCallTimelineResponse(
        session_id=session_id,
        tool_calls=[
            ToolCallItem(
                tool=item["tool"],
                args=item.get("args", {}),
                call_id=item.get("call_id", ""),
                output_preview=item.get("output_preview", ""),
                checkpoint_id=item.get("checkpoint_id", ""),
                step=item.get("step", -1),
            )
            for item in items
        ],
        total=len(items),
    )
