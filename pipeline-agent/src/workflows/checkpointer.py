"""
Checkpoint 工厂：Redis（生产）/ Memory（本地开发）双轨。

- CHECKPOINT_BACKEND=redis → RedisSaver，进程重启后可恢复，多 worker 共享
- CHECKPOINT_BACKEND=memory → MemorySaver，零依赖本地开发
- Redis 连接失败时自动降级为 MemorySaver（主链路不中断，仅 log 告警）

主图和子图共用同一个 checkpointer 实例，通过 thread_id 命名规范隔离：
  主图：  session_id
  子图：  subgraph:{session_id}

存储结构（Redis，decode_responses=True）：
  checkpoint:ckpt:{thread}:{ns}:{ckpt_id}   → JSON {cp, meta, parent}
  checkpoint:blob:{thread}:{ns}:{ch}:{ver}  → JSON {"t":..., "b":...} 或 "empty"
  checkpoint:write:{thread}:{ns}:{ckpt_id}  → JSON list of [task_id, idx, serialized]
  checkpoint:idx:{thread}:{ns}              → list（插入顺序 = 时间顺序，UUID6 单调递增）
  checkpoint:meta:{thread}                 → JSON list of namespace 字符串
"""

from __future__ import annotations

import base64
import json
import random
from typing import Any, AsyncIterator, Iterator, Mapping, Optional, Sequence, Tuple

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
)
from langgraph.checkpoint.memory import MemorySaver
from redis import Redis

from src.config import get_redis, settings
from src.utils import logger

_EMPTY_BLOB = "empty"

# WRITES_IDX_MAP 的逆映射：特殊写入 idx（ERROR/SCHEDULED/INTERRUPT/RESUME）→ 虚拟 channel 名。
# LangGraph 引擎内部识别虚拟名，正常 invoke/update_state 路径不会用到，
# 只是让 get_tuple/list 的 pending_writes 里 channel 字段不丢失。
_REVERSE_WRITES_IDX_MAP = {v: k for k, v in WRITES_IDX_MAP.items()}


def _channel_name_for_write_idx(channel_field: Any) -> str:
    """put_writes 时把特殊 idx（-3 等）存成虚拟 channel 名；普通 int idx 原样存。

    channel_field 是 LangGraph 传来的 channel 字符串（如 "__interrupt__"）或普通 int idx。
    WRITES_IDX_MAP.get(channel_field) 对 str channel 返回 None，对特殊常量返回负 idx。
    """
    special_idx = WRITES_IDX_MAP.get(channel_field)
    if special_idx is not None:
        return _REVERSE_WRITES_IDX_MAP[special_idx]
    return str(channel_field)


# ═══════════════════════════════════════════════════════════════
# RedisSaver — 基于 Redis 的持久化 checkpointer
# ═══════════════════════════════════════════════════════════════


class RedisSaver(BaseCheckpointSaver[str]):
    """Redis-backed checkpoint saver。

    设计要点：
    - 用 list（而非 zset）做线程内 checkpoint 索引：插入顺序即时间顺序
      （LangGraph 用 UUID6 做 checkpoint id，单调递增），避免 zset 分数
      无法承载字符串 UUID 的问题。
    - 所有 value 都是 JSON 字符串，兼容 decode_responses=True 的客户端。
    - TTL 统一用 CHECKPOINT_PENDING_TTL_SECONDS，超时后线程历史自动清除。
    - 超出 max_history 时裁剪最旧的 checkpoint（LTRIM 尾部）。
    """

    def __init__(
        self,
        redis_client: Redis,
        *,
        pending_ttl_seconds: int = 1800,
        max_history: int = 200,
    ) -> None:
        super().__init__()
        self._redis = redis_client
        self._pending_ttl = pending_ttl_seconds
        self._max_history = max_history

    # ── 内部 key 构造 ────────────────────────────────────────────

    def _k_ckpt(self, thread: str, ns: str, ckpt_id: str) -> str:
        return f"checkpoint:ckpt:{thread}:{ns}:{ckpt_id}"

    def _k_blob(self, thread: str, ns: str, ch: str, ver: str) -> str:
        return f"checkpoint:blob:{thread}:{ns}:{ch}:{ver}"

    def _k_writes(self, thread: str, ns: str, ckpt_id: str) -> str:
        return f"checkpoint:write:{thread}:{ns}:{ckpt_id}"

    def _k_idx(self, thread: str, ns: str) -> str:
        return f"checkpoint:idx:{thread}:{ns}"

    def _k_meta(self, thread: str) -> str:
        return f"checkpoint:meta:{thread}"

    # ── 序列化辅助 ───────────────────────────────────────────────

    def _serialize_ckpt(
        self,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        parent_id: Optional[str],
    ) -> str:
        """将 checkpoint + metadata + parent_id 序列化为单个 JSON 字符串。

        channel_values 里的消息对象是 LangChain Message，不可直接 JSON 化。
        做法：非 channel_values 字段走 serde（msgpack/json）序列化；
        channel_values 里的每个值单独走 serde，结果以 {channel: base64} 形式
        并入 JSON。这样 round-trip 后消息对象类型无损。
        """
        type_tag, rest_payload = self.serde.dumps_typed(
            {"cp": {k: v for k, v in checkpoint.items() if k != "channel_values"}, "meta": metadata, "parent": parent_id}
        )
        channel_values = checkpoint.get("channel_values", {}) or {}
        serialized_cv: dict = {}
        for ch, val in channel_values.items():
            cv_tag, cv_payload = self.serde.dumps_typed(val)
            serialized_cv[ch] = {"t": cv_tag, "b": base64.b64encode(cv_payload).decode("ascii")}

        return json.dumps(
            {
                "t": type_tag,
                "b": base64.b64encode(rest_payload).decode("ascii"),
                "cv": serialized_cv,
            }
        )

    def _deserialize_ckpt(self, raw: str) -> Tuple[Checkpoint, CheckpointMetadata, Optional[str]]:
        data = json.loads(raw)
        payload = base64.b64decode(data["b"])
        decoded = self.serde.loads_typed((data["t"], payload))
        checkpoint = decoded["cp"]
        # 还原 channel_values
        cv: dict = {}
        for ch, ser in (data.get("cv") or {}).items():
            cv[ch] = self.serde.loads_typed((ser["t"], base64.b64decode(ser["b"])))
        checkpoint["channel_values"] = cv
        return checkpoint, decoded["meta"], decoded.get("parent")

    def _serialize_blob(self, value: Any) -> str:
        """非空值：serde.dumps_typed → (type_tag, bytes) → base64 JSON。"""
        type_tag, payload = self.serde.dumps_typed(value)
        return json.dumps({"t": type_tag, "b": base64.b64encode(payload).decode("ascii")})

    def _deserialize_blob(self, raw: str) -> Any:
        data = json.loads(raw)
        payload = base64.b64decode(data["b"])
        return self.serde.loads_typed((data["t"], payload))

    @staticmethod
    def _to_str(raw: Any) -> str:
        """decode_responses=True 时 raw 是 str；保险起见也处理 bytes。"""
        return raw.decode("utf-8") if isinstance(raw, bytes) else raw

    # ── 删除辅助 ───────────────────────────────────────────────

    def _delete_checkpoint_keys(self, thread: str, ns: str, ckpt_id: str) -> None:
        """删除一个 checkpoint 的全部 key（本体 + writes + blobs）。

        blob key 里带 channel version，必须从 checkpoint 的 channel_versions
        里读出才能精确删除——否则 max_history 裁剪 / delete_thread 后
        checkpoint:blob:* 会永久残留（内存泄漏）。
        """
        raw = self._redis.get(self._k_ckpt(thread, ns, ckpt_id))
        if raw is not None:
            try:
                cp, _, _ = self._deserialize_ckpt(self._to_str(raw))
                for ch, ver in cp.get("channel_versions", {}).items():
                    self._redis.delete(self._k_blob(thread, ns, ch, ver))
            except Exception:  # noqa: BLE001 - 坏数据不阻断清理
                pass
        self._redis.delete(self._k_ckpt(thread, ns, ckpt_id))
        self._redis.delete(self._k_writes(thread, ns, ckpt_id))

    # ── 核心方法实现 ─────────────────────────────────────────────

    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        thread = config["configurable"]["thread_id"]
        ns = config["configurable"].get("checkpoint_ns", "")
        ckpt_id = get_checkpoint_id(config)

        if ckpt_id is None:
            # 取该线程最新的 checkpoint（list 尾部是最新）
            idx_key = self._k_idx(thread, ns)
            all_ids = self._redis.lrange(idx_key, -1, -1)
            if not all_ids:
                return None
            ckpt_id = self._to_str(all_ids[0])

        raw = self._redis.get(self._k_ckpt(thread, ns, ckpt_id))
        if raw is None:
            return None

        checkpoint, metadata, parent_id = self._deserialize_ckpt(self._to_str(raw))

        # 加载 pending_writes（blob 存的是完整值，无需再读 checkpoint blob）
        writes_raw = self._redis.get(self._k_writes(thread, ns, ckpt_id))
        pending_writes: Optional[list] = []
        if writes_raw is not None:
            writes_list = json.loads(self._to_str(writes_raw))
            pending_writes = [
                (w[0], w[1], self._deserialize_blob(w[2]))
                for w in writes_list
            ]

        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread,
                    "checkpoint_ns": ns,
                    "checkpoint_id": ckpt_id,
                }
            },
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=(
                {
                    "configurable": {
                        "thread_id": thread,
                        "checkpoint_ns": ns,
                        "checkpoint_id": parent_id,
                    }
                }
                if parent_id
                else None
            ),
            pending_writes=pending_writes,
        )

    def list(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[Mapping[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        if config is None:
            # 全量遍历所有线程
            for meta_key in self._redis.scan_iter(match="checkpoint:meta:*"):
                meta_str = self._to_str(meta_key)
                # key 格式：checkpoint:meta:{thread}
                thread = meta_str.split(":", 2)[2]
                raw_meta = self._redis.get(meta_key)
                if raw_meta is None:
                    continue
                namespaces = json.loads(self._to_str(raw_meta))
                for ns in namespaces:
                    yield from self._list_for_ns(thread, ns, filter, limit)
            return

        thread = config["configurable"]["thread_id"]
        ns = config["configurable"].get("checkpoint_ns", "")
        yield from self._list_for_ns(thread, ns, filter, limit)

    def _list_for_ns(
        self,
        thread: str,
        ns: str,
        filter: Optional[Mapping[str, Any]],
        limit: Optional[int],
    ) -> Iterator[CheckpointTuple]:
        idx_key = self._k_idx(thread, ns)
        # list 尾部是最新；取尾部 limit 个再反转成 newest-first
        if limit is None:
            ids = self._redis.lrange(idx_key, 0, -1)
        else:
            ids = self._redis.lrange(idx_key, -(limit), -1)
        # ids 是 oldest→newest（list 顺序）；反转成 newest→oldest
        for ckpt_id in reversed(ids):
            ckpt_id_str = self._to_str(ckpt_id)
            tup = self.get_tuple(
                {
                    "configurable": {
                        "thread_id": thread,
                        "checkpoint_ns": ns,
                        "checkpoint_id": ckpt_id_str,
                    }
                }
            )
            if tup is None:
                continue
            if filter:
                metadata = tup.metadata
                if not all(metadata.get(k) == v for k, v in filter.items()):
                    continue
            yield tup

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        thread = config["configurable"]["thread_id"]
        ns = config["configurable"].get("checkpoint_ns", "")
        parent_id = get_checkpoint_id(config)

        ckpt_id = checkpoint["id"]
        pipe = self._redis.pipeline()

        # 存 checkpoint 本体（含 channel_values，与 MemorySaver 存储结构一致）
        pipe.set(
            self._k_ckpt(thread, ns, ckpt_id),
            self._serialize_ckpt(checkpoint, metadata, parent_id),
            ex=self._pending_ttl,
        )

        # 存 blobs：对 checkpoint 里所有 channel 都写 blob，
        # 与 MemorySaver 行为一致（它用 channel_values 全量快照）。
        channel_values: dict = checkpoint.get("channel_values", {})
        all_channel_versions: dict = checkpoint.get("channel_versions", {})
        for ch, ver in all_channel_versions.items():
            blob_key = self._k_blob(thread, ns, ch, ver)
            if ch in channel_values and channel_values[ch] is not None:
                pipe.set(blob_key, self._serialize_blob(channel_values[ch]), ex=self._pending_ttl)
            else:
                pipe.set(blob_key, _EMPTY_BLOB, ex=self._pending_ttl)

        # 线程级 meta（记录该线程有哪些 namespace）
        meta_key = self._k_meta(thread)
        meta_raw = self._redis.get(meta_key)
        namespaces = (
            json.loads(self._to_str(meta_raw)) if meta_raw else []
        )
        if ns not in namespaces:
            namespaces.append(ns)
            pipe.set(meta_key, json.dumps(namespaces))

        # 索引：追加到 list 尾部（最新在尾部）
        idx_key = self._k_idx(thread, ns)
        pipe.rpush(idx_key, ckpt_id)
        pipe.execute()

        # 裁剪超出 max_history 的旧 checkpoint（list 头部最旧）。
        # 必须删除被裁剪 checkpoint 的本体/writes/blob，否则 blob 永久残留。
        all_ids = self._redis.lrange(idx_key, 0, -1)
        if len(all_ids) > self._max_history:
            for old_id in all_ids[: len(all_ids) - self._max_history]:
                self._delete_checkpoint_keys(thread, ns, self._to_str(old_id))
            self._redis.ltrim(idx_key, -(self._max_history), -1)

        return {
            "configurable": {
                "thread_id": thread,
                "checkpoint_ns": ns,
                "checkpoint_id": ckpt_id,
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[Tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread = config["configurable"]["thread_id"]
        ns = config["configurable"].get("checkpoint_ns", "")
        ckpt_id = config["configurable"]["checkpoint_id"]

        outer_key = self._k_writes(thread, ns, ckpt_id)
        existing_raw = self._redis.get(outer_key)
        existing: list = (
            json.loads(self._to_str(existing_raw)) if existing_raw else []
        )

        for idx, (ch, val) in enumerate(writes):
            write_idx = WRITES_IDX_MAP.get(ch, idx)
            # 避免重复写入（同一 task 同一 idx 只写一次）
            if write_idx >= 0 and any(e[0] == task_id and e[1] == write_idx for e in existing):
                continue
            serialized = self._serialize_blob(val)
            # channel 字段存虚拟 channel 名（可逆），而非原始 idx，
            # 避免 get_tuple 读回时 channel 丢失导致 pending_writes 形状不一致。
            channel_to_store = _channel_name_for_write_idx(ch)
            existing.append([task_id, channel_to_store, serialized])

        self._redis.set(outer_key, json.dumps(existing), ex=self._pending_ttl)

    def delete_thread(self, thread_id: str) -> None:
        meta_raw = self._redis.get(self._k_meta(thread_id))
        namespaces: list = (
            json.loads(self._to_str(meta_raw)) if meta_raw else [""]
        )
        for ns in namespaces:
            idx_key = self._k_idx(thread_id, ns)
            ids = self._redis.lrange(idx_key, 0, -1)
            for ckpt_id in ids:
                self._delete_checkpoint_keys(thread_id, ns, self._to_str(ckpt_id))
            self._redis.delete(idx_key)
        self._redis.delete(self._k_meta(thread_id))

    # ── 异步版本（同步 Redis 客户端，直接委托）───────────────────

    async def aget_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        return self.get_tuple(config)

    async def alist(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[Mapping[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> AsyncIterator[CheckpointTuple]:
        for item in self.list(config, filter=filter, before=before, limit=limit):
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return self.put(config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[Tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        self.put_writes(config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        self.delete_thread(thread_id)

    def get_next_version(self, current: Optional[str], channel: None) -> str:
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(current.split(".")[0])
        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016}"


# ═══════════════════════════════════════════════════════════════
# 工厂
# ═══════════════════════════════════════════════════════════════

_checkpointer_instance: Optional[BaseCheckpointSaver] = None
_checkpoint_redis_client: Optional[Any] = None


def get_checkpoint_redis_client() -> Any:
    """返回 checkpoint 专用 Redis 客户端（CHECKPOINT_REDIS_URL，独立池 max 100）。

    与业务 Redis（get_redis()，db 0，共享池 max 20）分离：
    - 避免高并发下连接池耗尽
    - request_id→thread_id 映射与 checkpoint 写同一个 Redis，重启后一致可读
    """
    global _checkpoint_redis_client
    if _checkpoint_redis_client is None:
        import redis as redis_lib

        url = getattr(settings, "CHECKPOINT_REDIS_URL", "") or settings.REDIS_URL
        _checkpoint_redis_client = redis_lib.Redis.from_url(
            url, max_connections=100, decode_responses=True
        )
    return _checkpoint_redis_client


def get_checkpointer() -> BaseCheckpointSaver:
    """返回全局单例 checkpointer。

    CHECKPOINT_BACKEND=redis → RedisSaver
    CHECKPOINT_BACKEND=memory → MemorySaver
    Redis 连接失败 → 降级 MemorySaver + 告警日志
    """
    global _checkpointer_instance
    if _checkpointer_instance is not None:
        return _checkpointer_instance

    backend = getattr(settings, "CHECKPOINT_BACKEND", "memory")

    if backend == "redis":
        try:
            # 用 CHECKPOINT_REDIS_URL（与业务 Redis 分离）创建独立连接池，
            # max_connections=100 避免高并发下 MaxConnectionsError。
            # 之前用 get_redis() 共享池（max 20）且忽略 CHECKPOINT_REDIS_URL，
            # 导致：① 配置空转 ② 多线程压测连接池耗尽。
            redis_client = get_checkpoint_redis_client()
            # 探活：连接失败立即降级
            redis_client.ping()
            pending_ttl = getattr(settings, "CHECKPOINT_PENDING_TTL_SECONDS", 1800)
            max_history = getattr(settings, "CHECKPOINT_MAX_HISTORY", 200)
            _checkpointer_instance = RedisSaver(
                redis_client=redis_client,
                pending_ttl_seconds=pending_ttl,
                max_history=max_history,
            )
            logger.info(
                "Checkpointer: Redis backend initialized (ttl={}s, max_history={}, pool=100)",
                pending_ttl,
                max_history,
            )
            return _checkpointer_instance
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis checkpointer unavailable, falling back to MemorySaver: {}", exc)

    _checkpointer_instance = MemorySaver()
    logger.info("Checkpointer: Memory backend initialized")
    return _checkpointer_instance


def reset_checkpointer() -> None:
    """测试用：重置全局单例。"""
    global _checkpointer_instance
    _checkpointer_instance = None
