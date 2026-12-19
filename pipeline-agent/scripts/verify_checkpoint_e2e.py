"""
端到端验证：真实 LLM + 真实 ReAct 主图 + Redis checkpointer

验证项：
  1. 真实 LLM 跑完整主图，checkpoint 写入 Redis（get_state_history）
  2. 从中间 checkpoint replay（invoke(None)）—— 任务中断后的断点续跑
  3. update_state fork + resume —— 状态回退（Time Travel，原历史保留）
  4. 跨进程读取（新 saver 实例读回旧 checkpoint）—— 模拟进程重启
  5. 工具调用记录提取（get_tool_call_timeline）

前置：
  - Redis 在线（redis-cli ping → PONG）
  - oMLX 在线且 .env 里的模型名匹配（~/.omlx/bin/omlx start）

运行：
  cd pipeline-agent
  .venv/bin/python3 scripts/verify_checkpoint_e2e.py

注意：CHECKPOINT_BACKEND 必须在 import src.config 之前设为 redis
      （pydantic-settings 中环境变量优先级高于 .env 文件）。
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

# 必须在 import src.config 之前设置
os.environ["CHECKPOINT_BACKEND"] = "redis"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from src.config import get_redis, settings  # noqa: E402
from src.utils import logger  # noqa: E402


RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))


def main() -> int:
    from src.workflows.checkpoint_store import (
        extract_tool_calls,
        get_state_history,
        get_tool_call_timeline,
    )
    from src.workflows.checkpointer import RedisSaver, get_checkpointer
    from src.workflows.graph import get_workflow

    print("=" * 70)
    print("LangGraph Checkpoint 端到端验证（真实 LLM + 真实主图 + Redis）")
    print("=" * 70)
    print(f"  LLM: {settings.final_synthesis_model_name} @ {settings.OPENAI_API_BASE}")
    print(f"  CHECKPOINT_BACKEND: {settings.CHECKPOINT_BACKEND}")

    checkpointer = get_checkpointer()
    check("checkpointer 为 RedisSaver", isinstance(checkpointer, RedisSaver), type(checkpointer).__name__)

    wf = get_workflow()
    app = wf.app
    thread_id = f"e2e-{uuid.uuid4().hex[:10]}"
    config = {"configurable": {"thread_id": thread_id}}

    # ── 1. 真实 LLM 跑完整主图 ────────────────────────────────
    print("\n[1] 真实 LLM 跑完整 ReAct 主图（约 10-30s）...")
    try:
        result = app.invoke(
            {"messages": [{"role": "user", "content": "你好，请简短回复一句话。"}]},
            config=config,
        )
        msgs = result.get("messages", []) if result else []
        check("主图 invoke 返回消息", len(msgs) >= 2, f"{len(msgs)} 条消息")
        last_content = str(getattr(msgs[-1], "content", ""))[:80] if msgs else ""
        check("LLM 产生回复", bool(last_content), repr(last_content))
    except Exception as exc:  # noqa: BLE001
        check("主图 invoke 成功", False, str(exc)[:200])
        return _finish()

    # ── 2. checkpoint 写入 Redis + history ────────────────────
    print("\n[2] 检查 Redis checkpoint 历史...")
    history = get_state_history(thread_id)
    check("get_state_history 返回多步 checkpoint", len(history) >= 2, f"{len(history)} 个 checkpoint")

    # 直接查 Redis key（验证真的持久化了）
    raw_keys = list(get_redis().scan_iter(match=f"checkpoint:ckpt:{thread_id}:*"))
    check("Redis 中存在 checkpoint key", len(raw_keys) >= 2, f"{len(raw_keys)} 个 key")

    # step 从大到小（newest first）
    steps = [item["step"] for item in history]
    check("history 按 newest-first 排序", steps == sorted(steps, reverse=True), f"steps={steps}")

    # ── 3. 断点续跑：从中间 checkpoint replay ────────────────
    print("\n[3] 从中间 checkpoint replay（断点续跑，再调一次真实 LLM）...")
    replay_target = None
    for item in history:
        # 找 next 非空且不是最后的 checkpoint（即 agent 待执行的状态）
        if item["next"] and "agent" in item["next"]:
            replay_target = item
            break
    if replay_target is None:
        # 主图跑完的 history 里 next 都为空；用倒数第二个（loop checkpoint）
        replay_target = history[1] if len(history) >= 2 else history[0]

    replay_config = {
        "configurable": {
            "thread_id": thread_id,
            "checkpoint_id": replay_target["checkpoint_id"],
        }
    }
    try:
        replay_result = app.invoke(None, replay_config)
        replay_msgs = replay_result.get("messages", []) if replay_result else []
        check("从 checkpoint replay 成功", bool(replay_result), f"replay 后 {len(replay_msgs)} 条消息")
        check(
            "replay 不丢失历史消息",
            len(replay_msgs) >= len(msgs) - 1,
            f"原 {len(msgs)} 条 → replay 后 {len(replay_msgs)} 条",
        )
    except Exception as exc:  # noqa: BLE001
        check("从 checkpoint replay 成功", False, str(exc)[:200])

    # ── 4. 状态回退：update_state fork + resume ──────────────
    print("\n[4] 状态回退（update_state fork，原历史保留，从回退点继续）...")
    # 选中间 checkpoint（step=0, next=('agent',)）作为回退点：
    # fork 后 next 应仍指向 agent 的后继，而不是从头重跑。
    fork_base = history[1] if len(history) >= 2 else history[-1]
    try:
        fork_config = app.update_state(
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_id": fork_base["checkpoint_id"],
                }
            },
            {"messages": [HumanMessage(content="[fork 修改] 重新问一遍")]},
            # 不传 as_node：让 LangGraph 自动推断，
            # fork 的 next 指向原节点后继（真正的"从回退点继续"）
        )
        fork_ckpt_id = fork_config["configurable"]["checkpoint_id"]
        check("update_state 创建新 fork checkpoint", bool(fork_ckpt_id), fork_ckpt_id[:16] + "...")

        history_after = get_state_history(thread_id)
        check("fork 后 checkpoint 数量增加", len(history_after) > len(history), f"{len(history)} → {len(history_after)}")

        all_ids = {item["checkpoint_id"] for item in history_after}
        check(
            "原历史 checkpoint 完整保留",
            all(item["checkpoint_id"] in all_ids for item in history),
            f"原 {len(history)} 个 checkpoint 都还在",
        )

        update_sources = [item["source"] for item in history_after if item["source"] == "update"]
        check("存在 source=update 的 fork checkpoint", len(update_sources) >= 1, f"{len(update_sources)} 个")

        # fork checkpoint 应保留 messages channel（不传 as_node 时自动继承）
        fork_state = app.get_state(fork_config)
        fork_msgs = fork_state.values.get("messages", []) if fork_state and fork_state.values else []
        check("fork checkpoint 保留 messages", len(fork_msgs) >= 2, f"{len(fork_msgs)} 条消息")
        check(
            "fork 的 next 指向原节点后继（非从头重跑）",
            bool(fork_state and fork_state.next) and "__start__" not in fork_state.next,
            f"next={list(fork_state.next) if fork_state else []}",
        )
    except Exception as exc:  # noqa: BLE001
        check("update_state fork 成功", False, str(exc)[:200])

    # ── 5. 跨进程读取（新 saver 实例）────────────────────────
    print("\n[5] 跨进程读取（新 RedisSaver 实例模拟进程重启）...")
    try:
        new_saver = RedisSaver(get_redis(), pending_ttl_seconds=1800, max_history=200)
        # 读 fork checkpoint（它保留了 messages channel）
        tup = new_saver.get_tuple(
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": "",
                    "checkpoint_id": fork_ckpt_id,
                }
            }
        )
        check("新 saver 实例读到 fork checkpoint", tup is not None, fork_ckpt_id[:16] + "..." if tup else "None")
        check(
            "跨进程读回消息内容",
            tup is not None and bool(tup.checkpoint.get("channel_values", {}).get("messages")),
            "messages channel 非空" if tup else "",
        )
        # 也验证不带 checkpoint_id 能读到最新
        latest_tup = new_saver.get_tuple(
            {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
        )
        check("新 saver 实例读到最新 checkpoint", latest_tup is not None)
    except Exception as exc:  # noqa: BLE001
        check("跨进程读取成功", False, str(exc)[:200])

    # ── 6. 工具调用记录 ──────────────────────────────────────
    print("\n[6] 工具调用记录提取...")
    try:
        tool_calls = get_tool_call_timeline(thread_id)
        check("get_tool_call_timeline 可调用", isinstance(tool_calls, list), f"{len(tool_calls)} 次工具调用")
        extracted = extract_tool_calls(thread_id)
        check("extract_tool_calls 可调用", isinstance(extracted, list), f"{len(extracted)} 次工具调用")
    except Exception as exc:  # noqa: BLE001
        check("工具调用记录提取成功", False, str(exc)[:200])

    # ── 清理 ─────────────────────────────────────────────────
    print("\n[7] 清理测试 thread...")
    try:
        checkpointer.delete_thread(thread_id)
        remaining = list(get_redis().scan_iter(match=f"checkpoint:ckpt:{thread_id}:*"))
        check("delete_thread 清理干净", len(remaining) == 0, f"剩余 {len(remaining)} 个 key")
    except Exception as exc:  # noqa: BLE001
        check("delete_thread 成功", False, str(exc)[:200])

    return _finish()


def _finish() -> int:
    print("\n" + "=" * 70)
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    print(f"结果：{passed}/{total} 通过")
    failed = [(name, detail) for name, ok, detail in RESULTS if not ok]
    if failed:
        print("失败项：")
        for name, detail in failed:
            print(f"  - {name}: {detail}")
    print("=" * 70)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
