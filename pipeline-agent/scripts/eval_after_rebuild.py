#!/usr/bin/env python3
"""等待索引重建完成，然后依次跑原始/优化两轮评测。避免人工反复轮询。

用法：HF_HUB_OFFLINE=1 .venv/bin/python scripts/eval_after_rebuild.py
"""
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LOG_DIR = os.path.join(ROOT, "logs")
REBUILD_LOG = os.path.join(LOG_DIR, "rebuild_bge_index.log")
PY = os.path.join(ROOT, ".venv", "bin", "python")
EVAL = os.path.join(ROOT, "scripts", "eval_ragas_metrics.py")


def wait_for_rebuild(timeout_s: int = 3600) -> bool:
    print("[watch] 等待索引重建完成...", flush=True)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with open(REBUILD_LOG, encoding="utf-8", errors="ignore") as f:
                if "[rebuild] 完成" in f.read():
                    print("[watch] 重建已完成", flush=True)
                    return True
        except FileNotFoundError:
            pass
        time.sleep(10)
    print("[watch] 超时：重建未在限定时间内完成", flush=True)
    return False


def run_eval(mode: str, out_name: str, log_name: str) -> None:
    out = os.path.join(ROOT, out_name)
    log = os.path.join(LOG_DIR, log_name)
    if os.path.exists(out):
        os.remove(out)
    cmd = [
        PY, EVAL,
        "--mode", mode,
        "--golden", "curated",
        "--limit", "14",
        "--top-k", "5",
        "--out", out,
    ]
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    print(f"[eval] 启动 {mode} -> {out_name}", flush=True)
    with open(log, "w", encoding="utf-8") as lf:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
    print(f"[eval] {mode} 完成，报告: {out} (exists={os.path.exists(out)})", flush=True)


def main() -> int:
    if not wait_for_rebuild():
        return 1
    # 第二轮：原始（直连 hybrid，无优化）
    run_eval("retriever", "RAGAS评测-修复后-原始.md", "eval_fixed_retriever.log")
    # 第二轮：优化后（完整链路）
    run_eval("pipeline", "RAGAS评测-修复后-优化后.md", "eval_fixed_pipeline.log")
    print("[watch] 两轮评测全部完成", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
