"""
RedisSaver 压力测试：并发读写 + 大量 checkpoint 裁剪 + 线程隔离

验证项：
  1. 多线程并发写不同 thread 的 checkpoint，无串数据
  2. 单线程大量 checkpoint，max_history 裁剪生效
  3. 读写延迟统计

运行：
  cd pipeline-agent
  .venv/bin/python3 scripts/verify_checkpoint_stress.py
"""

from __future__ import annotations

import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ["CHECKPOINT_BACKEND"] = "redis"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402

from src.config import get_redis  # noqa: E402
from src.workflows.checkpointer import RedisSaver  # noqa: E402


RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))


def build_echo_app(saver: RedisSaver):
    def agent_node(state: MessagesState) -> dict:
        return {"messages": [AIMessage(content=f"echo:{state['messages'][-1].content}")]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent_node)
    graph.add_edge(START, "agent")
    graph.add_edge("agent", END)
    return graph.compile(checkpointer=saver)


def worker(idx: int, rounds: int, thread_id: str, saver: RedisSaver) -> tuple[int, str, float]:
    app = build_echo_app(saver)
    config = {"configurable": {"thread_id": thread_id}}
    start = time.perf_counter()
    for r in range(rounds):
        app.invoke({"messages": [HumanMessage(content=f"t{idx}-r{r}")]}, config=config)
    return idx, thread_id, time.perf_counter() - start


def main() -> int:
    print("=" * 70)
    print("RedisSaver 压力测试")
    print("=" * 70)

    # 用与生产一致的独立连接池（max 100），而非 get_redis() 的共享池（max 20）
    import redis as redis_lib
    from src.config import settings

    redis_client = redis_lib.Redis.from_url(
        settings.CHECKPOINT_REDIS_URL or settings.REDIS_URL,
        max_connections=100,
        decode_responses=True,
    )
    saver = RedisSaver(redis_client, pending_ttl_seconds=300, max_history=100)

    # ── 1. 并发写不同 thread ────────────────────────────────
    print("\n[1] 10 线程 × 10 轮并发写（100 次 invoke，约 200 checkpoint）...")
    threads = [f"stress-{uuid.uuid4().hex[:10]}" for _ in range(10)]
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = [
            pool.submit(worker, i, 10, tid, saver)
            for i, tid in enumerate(threads)
        ]
        results = [f.result() for f in as_completed(futures)]
    elapsed = time.perf_counter() - start
    check("并发写无异常", len(results) == 10, f"{len(results)} 个线程完成，耗时 {elapsed:.2f}s")

    # 校验每个线程的数据独立、完整
    # 每次 invoke 产生 3 个 checkpoint（input / loop / agent），10 轮 = 30
    all_ok = True
    for _idx, tid, _elapsed in results:
        history = list(saver.list({"configurable": {"thread_id": tid, "checkpoint_ns": ""}}))
        if len(history) != 30:  # 10 轮 × 3 checkpoint/轮
            all_ok = False
            print(f"    thread {tid}: 期望 30 checkpoint，实际 {len(history)}")
    check("每个线程的 checkpoint 数正确（30）", all_ok, "10 个线程各自 30 个 checkpoint")

    # 校验数据不串：每个线程最后一条消息应带自己的前缀（用 worker 返回的 idx 匹配）
    no_crosstalk = True
    for idx, tid, _elapsed in results:
        tup = saver.get_tuple({"configurable": {"thread_id": tid, "checkpoint_ns": ""}})
        msgs = tup.checkpoint.get("channel_values", {}).get("messages", []) if tup else []
        content = str(getattr(msgs[-1], "content", "")) if msgs else ""
        if f"t{idx}-r9" not in content:
            no_crosstalk = False
            print(f"    thread {tid} (worker {idx}): last msg = {content!r}，期望含 t{idx}-r9")
    check("线程间数据无串扰", no_crosstalk, "每个线程最后消息带自己的 worker 前缀")

    # 清理并发测试 thread
    for _idx, tid, _elapsed in results:
        saver.delete_thread(tid)

    # ── 2. max_history 裁剪 ─────────────────────────────────
    print("\n[2] 单线程写 60 个 checkpoint（max_history=10，验证裁剪）...")
    small_saver = RedisSaver(redis_client, pending_ttl_seconds=300, max_history=10)
    app = build_echo_app(small_saver)
    tid = f"stress-trim-{uuid.uuid4().hex[:10]}"
    config = {"configurable": {"thread_id": tid}}
    for i in range(30):
        app.invoke({"messages": [HumanMessage(content=f"round-{i}")]}, config=config)
    history = list(small_saver.list({"configurable": {"thread_id": tid, "checkpoint_ns": ""}}))
    check("max_history=10 裁剪生效", len(history) == 10, f"实际保留 {len(history)} 个")

    # 保留的是最新的（最后一条消息应为 round-29 的 echo）
    tup = small_saver.get_tuple(config)
    msgs = tup.checkpoint.get("channel_values", {}).get("messages", []) if tup else []
    last_content = str(getattr(msgs[-1], "content", "")) if msgs else ""
    check("裁剪后保留最新 checkpoint", "round-29" in last_content, f"last msg = {last_content!r}")

    small_saver.delete_thread(tid)

    # ── 3. 延迟统计 ─────────────────────────────────────────
    print("\n[3] 单次 put/get 延迟统计（100 次）...")
    lat_tid = f"stress-lat-{uuid.uuid4().hex[:10]}"
    latencies = []
    for i in range(100):
        t0 = time.perf_counter()
        app.invoke({"messages": [HumanMessage(content=f"lat-{i}")]}, config={"configurable": {"thread_id": lat_tid}})
        latencies.append((time.perf_counter() - t0) * 1000)
    avg = sum(latencies) / len(latencies)
    p95 = sorted(latencies)[int(len(latencies) * 0.95)]
    check("平均 invoke 延迟 < 50ms", avg < 50, f"avg={avg:.2f}ms, p95={p95:.2f}ms")
    saver.delete_thread(lat_tid)

    # 确认无残留测试 key
    leftovers = list(redis_client.scan_iter(match="checkpoint:*:stress-*"))
    check("测试 key 清理干净", len(leftovers) == 0, f"剩余 {len(leftovers)} 个")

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
