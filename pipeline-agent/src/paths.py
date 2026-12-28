"""项目级路径单一来源。

相对路径一律锚定 PROJECT_ROOT（src/ 的上级目录），绝不按运行时 cwd 漂移。
2026-12-25 事故根因：图腿模块把 `Path("knowledge_base")` 当模块常量，
eval 脚本从 pipeline-agent cwd 运行时 resolve 到生产知识库，把
knowledge_base/.registry/*.json 覆写掉。

env `PIPELINE_KB_ROOT` 供 eval/测试脚本重定向 .registry/.feedback 落盘。
注意：模块常量在 import 期求值，脚本必须在 import src 之前设置该 env
（先设 env、后 `load_dotenv(..., override=False)` 的顺序不会被 .env 冲掉）。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KB_ROOT_ENV = "PIPELINE_KB_ROOT"
_DEFAULT_KB_DIR_NAME = "knowledge_base"


def resolve_kb_root(root: Union[str, os.PathLike, None] = None) -> Path:
    """把知识库根路径解析成绝对路径。

    规则：
    - None / 空字符串 → 读 env `PIPELINE_KB_ROOT`（设了就用，expanduser 后取绝对）；
      未设 → `PROJECT_ROOT / "knowledge_base"`（默认生产行为，但不再随 cwd 漂移）。
    - 绝对路径 → 原样（调用方显式指定的优先）。
    - 相对路径 → 锚定 PROJECT_ROOT（不再相对 cwd）。

    测试/eval 用 monkeypatch 改模块常量或传绝对 tmp 路径的既有用法不受影响。
    """
    if root is None or (isinstance(root, str) and not root.strip()):
        env_val = os.environ.get(KB_ROOT_ENV)
        if env_val and env_val.strip():
            return Path(env_val).expanduser().resolve()
        return PROJECT_ROOT / _DEFAULT_KB_DIR_NAME
    p = Path(root)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p.expanduser()


def kb_registry_dir(root: Union[str, os.PathLike, None] = None) -> Path:
    """`.registry` 目录（communities/edges/graph_rank/document_graph 等落盘处）。"""
    return resolve_kb_root(root) / ".registry"
