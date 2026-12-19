"""
子图 HITL 端到端验证：真实 Plan-and-Execute 子图 + 真实 interrupt()
 + Redis checkpointer + request_id→thread_id 持久化映射 + 跨进程恢复

为避免慢 LLM，用 monkeypatch 替换 planner/agent/supervisor 为确定性假实现，
但图结构、节点编排、interrupt()、checkpointer、resume 全走真实代码。

验证项：
  1. run_plan_execute 跑到 calc_agent 后触发 HITL interrupt，返回 [HITL_WAITING]
  2. interrupt 状态持久化在 Redis（新 saver 实例可读，next 非空）
  3. request_id→thread_id 映射写入 Redis（模拟进程重启后仍能查到）
  4. resume_plan_execute 跨进程恢复，走完 synthesizer 返回最终回复

运行：
  cd pipeline-agent
  .venv/bin/python3 scripts/verify_subgraph_hitl_e2e.py
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

os.environ["CHECKPOINT_BACKEND"] = "redis"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))


def main() -> int:
    import src.workflows.nodes as nodes_mod
    import src.workflows.subgraph as subgraph_mod
    from src.config import get_redis

    print("=" * 70)
    print("子图 HITL 端到端验证（真实子图 + 真实 interrupt + Redis）")
    print("=" * 70)

    # ── monkeypatch：确定性假 agent，避免慢 LLM ────────────────
    class FakePlanner:
        def create_plan(self, user_input, context=None):
            return {
                "reasoning": "fake plan",
                "plan": [
                    {
                        "step_number": 1,
                        "description": "查询参数",
                        "agent": "data_agent",
                        "expected_output": "参数",
                        "depends_on": [],
                    },
                    {
                        "step_number": 2,
                        "description": "优化计算",
                        "agent": "calc_agent",
                        "expected_output": "方案",
                        "depends_on": [1],
                    },
                ],
            }

        def replan(self, *args, **kwargs):
            return self.create_plan("")

    class FakeDataAgent:
        def execute(self, task):
            return '{"pipeline": {"length": 1000}}'

    class FakeCalcAgent:
        def execute(self, task, available_data=None):
            # 返回两个方案 → 触发 hitl_check_node 的 interrupt（len(schemes)>1）
            return {
                "schemes": [
                    {"config": "ZMI480x2", "end_pressure": 0.5, "energy_consumption": 100},
                    {"config": "ZMI375x3", "end_pressure": 0.3, "energy_consumption": 90},
                ]
            }

    class FakeSupervisor:
        def synthesize_response_stream(self, user_input, completed_tasks, intent, on_chunk=None):
            text = "最终回复：已根据您选择的方案完成分析。"
            if on_chunk:
                on_chunk(text)
            return text

    nodes_mod.get_planner = lambda: FakePlanner()
    nodes_mod.get_data_agent = lambda: FakeDataAgent()
    nodes_mod.get_calc_agent = lambda: FakeCalcAgent()
    nodes_mod.get_supervisor = lambda: FakeSupervisor()
    # hitl_check_node 里用 get_hitl_manager() 写 Redis；保留真实实现（它只是存 request）

    # ── 1. run_plan_execute 触发 HITL ────────────────────────
    print("\n[1] 真实子图跑到 calc_agent 后触发 HITL interrupt...")
    out = subgraph_mod.run_plan_execute("请优化泵站方案")
    check("返回 [HITL_WAITING] 标记", out.startswith("[HITL_WAITING]"), out[:120])
    import json

    hitl_data = json.loads(out[len("[HITL_WAITING]"):])
    request_id = hitl_data.get("request_id", "")
    check("HITL 请求含 request_id", bool(request_id), request_id)
    check("HITL 请求含方案选项", len(hitl_data.get("options", [])) == 2, f"{len(hitl_data.get('options', []))} 个方案")

    # 从内存 pending dict 里取 thread_id（run_plan_execute 缓存的）
    pending = subgraph_mod._take_pending_run(request_id)
    check("内存 pending run 已缓存", pending is not None)
    if pending is None:
        return _finish()
    # 放回供 resume 用（这里模拟的是"进程没重启"路径；下面再测重启路径）
    subgraph_mod._cache_pending_run(request_id, pending["app"], pending["config"])
    thread_id = pending["config"]["configurable"]["thread_id"]
    check("子图 thread_id 带 subgraph: 前缀", thread_id.startswith("subgraph:"), thread_id)

    # ── 2. interrupt 状态持久化在 Redis ──────────────────────
    print("\n[2] 检查 interrupt 状态持久化在 Redis...")
    import redis as redis_lib
    from src.config import settings

    redis_client = redis_lib.Redis.from_url(settings.CHECKPOINT_REDIS_URL, max_connections=20, decode_responses=True)
    ckpt_keys = list(redis_client.scan_iter(match=f"checkpoint:ckpt:{thread_id}:*"))
    check("Redis 中有子图 checkpoint", len(ckpt_keys) >= 2, f"{len(ckpt_keys)} 个 ckpt key")

    # 新 saver 实例读最新 checkpoint，next 应非空（interrupt 暂停）
    from src.workflows.checkpointer import RedisSaver

    new_saver = RedisSaver(redis_client, pending_ttl_seconds=1800)
    tup = new_saver.get_tuple({"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}})
    check("新 saver 实例读到子图 checkpoint", tup is not None)
    if tup:
        has_interrupt = any(
            getattr(w[2], "value", None) is not None or w[1] == "__interrupt__"
            for w in (tup.pending_writes or [])
        )
        check("pending_writes 含 interrupt 记录", has_interrupt, f"{len(tup.pending_writes or [])} 条 writes")

    # ── 3. request_id→thread_id 映射写 Redis ─────────────────
    print("\n[3] 检查 request_id→thread_id 映射持久化...")
    mapped = redis_client.get(f"subgraph:thread_map:{request_id}")
    check(
        "Redis 中有 request_id→thread_id 映射",
        mapped == thread_id,
        f"映射值={mapped}",
    )

    # ── 4. 跨进程恢复：清空内存 pending dict + 内存映射模拟重启 ──
    print("\n[4] 模拟进程重启（清空内存缓存）后跨进程恢复...")
    subgraph_mod._pending_subgraph_runs.clear()
    subgraph_mod._thread_mapping.clear()
    check("内存 pending dict 已清空", len(subgraph_mod._pending_subgraph_runs) == 0)
    check("内存映射已清空", len(subgraph_mod._thread_mapping) == 0)

    resumed = subgraph_mod.resume_plan_execute(
        request_id=request_id,
        user_choice={"selected_option": "scheme_1", "comment": "选方案2"},
    )
    check("跨进程 resume 成功（completed）", resumed.get("status") == "completed", str(resumed)[:160])
    check("最终回复非空", bool(resumed.get("response")), str(resumed.get("response", ""))[:80])

    # ── 清理 ─────────────────────────────────────────────────
    print("\n[5] 清理测试 key...")
    new_saver.delete_thread(thread_id)
    redis_client.delete(f"subgraph:thread_map:{request_id}")
    # HITL request key（hitl_manager 写的）
    for key in redis_client.scan_iter(match=f"hitl:*:{request_id}"):
        redis_client.delete(key)
    remaining = list(redis_client.scan_iter(match=f"checkpoint:*:{thread_id}:*"))
    check("测试 checkpoint 清理干净", len(remaining) == 0, f"剩余 {len(remaining)} 个")

    return _finish()


def _finish() -> int:
    print("\n" + "=" * 70)
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    print(f"结果：{passed}/{total} 通过")
    failed = [(name, detail) for name, ok, detail in RESULTS if not ok]
    for name, detail in failed:
        print(f"  FAIL: {name}: {detail}")
    print("=" * 70)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
