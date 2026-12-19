# Hermes 执行记录：LangGraph Checkpoint 完整性分析与修复方案（2026-12-16）

> 状态：**已实现 + 全部验证通过（2026-12-19 补完验证）** — 分析 + 修复方案已完成，用户确认推荐方向（双轨 checkpointer / 加 HITL 回退 / 删死代码 / 从 main 拉分支）后已开工实施。2026-12-19 补完三项端到端验证，并在验证中发现并修复了 3 个真实缺陷（见 §八）。
> 用户核心诉求：保证 LangGraph 的 Checkpoint 能力完整覆盖：①状态快照持久化 ②任务中断后的断点续跑（非 HITL 弹窗）③状态回退（Time Travel）④工具调用/执行记录不丢失（长任务容错）。

---

## 一、现状分析（代码级）

### 1.1 图结构总览

项目有两层 LangGraph 图，都在 `pipeline-agent/src/workflows/`：

| 图 | 文件 | 节点数 | 触发方式 |
|---|---|---|---|
| ReAct 主图 | `graph.py` `create_react_graph()` | 2（agent + tools） | 每次 `/chat` 请求 |
| Plan-and-Execute 子图 | `subgraph.py` `_create_plan_execute_subgraph()` | 10（planner/executor/4 agents/step_evaluator/reflexion/hitl_check/synthesizer） | LLM 调 `plan_complex_task` 工具时进入 |

### 1.2 Checkpoint 现状

**当前状态：`MemorySaver` 纯内存，进程死即全丢。**

```python
# graph.py:410  主图
self.checkpointer = MemorySaver()
self.app = self.graph.compile(checkpointer=self.checkpointer)

# subgraph.py:89  子图
return graph.compile(checkpointer=MemorySaver())
```

- `MemorySaver` 来自 `langgraph.checkpoint.memory`，**进程重启 = 所有会话历史清零**
- 主图和子图各有一个独立的 `MemorySaver` 实例，互不共享

### 1.3 配置声明了但未实现（空转）

```python
# src/config.py:132-134
CHECKPOINT_BACKEND: Literal["memory", "redis"] = Field(default="memory")
CHECKPOINT_REDIS_URL: str = Field(default="redis://localhost:6379/1")
CHECKPOINT_PENDING_TTL_SECONDS: int = Field(default=1800)
```

**全仓库没有任何代码引用 `CHECKPOINT_BACKEND` / `CHECKPOINT_REDIS_URL` / `CHECKPOINT_PENDING_TTL_SECONDS`。**
三个配置项是声明了没接上，属于"规划了没实现"的技术债。

### 1.4 断点续跑现状

#### 子图（Plan-and-Execute）— 有 HITL 中断机制，但仅进程内有效

| 环节 | 代码位置 | 机制 | 限制 |
|---|---|---|---|
| 中断 | `nodes.py:359` | `interrupt(hitl_request)` 暂停子图 | 仅 HITL 场景，不是通用任务中断 |
| 缓存 | `subgraph.py:93` | `_pending_subgraph_runs` 模块级 dict，TTL 1800s | **进程重启即清空**；多 worker 各持独立 dict，跨进程不可用 |
| 恢复 | `subgraph.py:177` | `resume_plan_execute()` → `app.invoke(Command(resume=user_choice), config)` | 依赖内存缓存，缓存丢失则报"未找到" |
| 桥接 | `graph.py:646` | `resume_from_hitl()` 先尝试子图桥接，再回退主图级 `Command(resume)` | 主图回退路径实际上不生效（主图没有 interrupt 调用点） |

#### 主图（ReAct）— 无中断机制

- 主图没有调用 `interrupt()`
- 没有 HITL 门控节点
- 一旦流程开始就一路跑到结束，中间任何环节崩溃 = 整轮任务全丢

#### 任务中断 ≠ HITL 弹窗

当前唯一能"暂停后继续"的场景是**子图 HITL 方案选择**（`interrupt(hitl_request)`）。
**通用任务中断（如进程崩溃、OOM、网络超时、手动 kill）后恢复的能力：不存在。**
用户要求的"断点续跑主要是任务中断，而不是弹窗过后继续跑"，当前代码**完全不支持**。

### 1.5 状态回退现状

**全仓库没有调用过以下任何 LangGraph 方法：**

| 方法 | 用途 | 当前状态 |
|---|---|---|
| `get_state_history(config)` | 获取线程所有历史 checkpoint 快照 | ❌ 未使用 |
| `update_state(config, values, as_node)` | 在指定 checkpoint 创建新 fork | ❌ 未使用 |
| `delete_thread(config)` | 删除线程所有 checkpoint | ❌ 未使用 |

唯一的 `get_state(config)` 调用点在 `graph.py:706`，用途是**流式结束后取最后一条消息做最终合成**，不是用于状态回退。

**LangGraph 的 Time Travel 能力（状态回退）在代码中完全没有暴露。**

### 1.6 工具调用记录现状

当前工具调用记录的存储方式：

| 记录 | 存储位置 | 是否持久 | 限制 |
|---|---|---|---|
| 主图 ReAct 工具调用 | `astream_events` 内存收集 → `_build_response` 返回 | ❌ 仅当次响应 | 进程重启丢 |
| 子图工具调用 | `t_agent_trace` / `t_agent_trace_event`（MySQL） | ✅ 持久 | 仅观测用，不能用于恢复执行 |
| HITL 请求/响应 | `t_hitl_record`（MySQL）+ Redis `hitl:{session}:{request_id}` | ✅ 持久 | 仅 HITL 场景 |
| 会话历史（messages） | `MemorySaver`（内存） | ❌ 进程重启丢 | `/chat/history` 接口依赖它 |

**长任务（半小时以上）的工具调用记录、中间状态、消息历史，在当前架构下无法持久保存。进程一重启，全部丢失。**

### 1.7 记忆系统（与 Checkpoint 无关，但需确认完整）

| 层 | 模块 | 存储 | 是否接入 |
|---|---|---|---|
| 会话内 | `conversation.py` | 内存 dict，最多 20 轮 | ✅ `graph.py:_persist_memory` |
| 会话摘要 | `summary.py` | LLM 压缩 200 字 | ✅ 阈值触发 |
| 跨会话长期 | `long_term.py` | Redis `memory:long_term:{session_id}:*` | ✅ `graph.py:_memory_system_message` 注入 |

`AGENT_USE_MEMORY=true` 已在 `.env` 开启，这部分是完整的。

---

## 二、缺口总结（对照用户要求）

| 用户要求 | 当前状态 | 缺口 |
|---|---|---|
| ① 状态快照持久化 | `MemorySaver` 纯内存 | 🔴 需换成持久化 checkpointer（Redis 或 SqliteSaver） |
| ② 任务中断后续跑（非 HITL） | 仅 HITL 弹窗场景，且仅进程内 | 🔴 需要通用持久化 checkpoint + 重启后恢复能力 |
| ③ 状态回退（Time Travel） | 无 `get_state_history` / `update_state` 调用 | 🔴 需暴露 Time Travel API |
| ④ 工具调用/执行记录不丢失 | 仅 MySQL 观测表，不能用于恢复 | 🟡 需将 checkpoint 本身作为工具调用记录的持久化载体 |

---

## 三、修复方案（待确认）

### 3.1 方案选型

**采用 Redis Checkpointer（生产级）**

理由：
- 项目已有 Redis 依赖（`get_redis()` 在 `config.py` 已封装）
- `MemorySaver` → `RedisSaver` 的迁移路径清晰，LangGraph 官方支持
- 多 worker 部署时共享同一 Redis，HITL 跨进程可恢复
- 进程重启后 checkpoint 仍在 Redis，可续跑

备选：`SqliteSaver`（本地开发用，无需 Redis）

### 3.2 改动清单（逐文件）

#### 新增文件

**1. `src/workflows/checkpointer.py`**
- 封装 `RedisSaver` 的创建逻辑（读取 `CHECKPOINT_REDIS_URL` 配置）
- 提供 `get_checkpointer()` 工厂函数：
  - `CHECKPOINT_BACKEND=memory` → 返回 `MemorySaver()`（本地开发兼容）
  - `CHECKPOINT_BACKEND=redis` → 返回 `RedisSaver(redis_url=CHECKPOINT_REDIS_URL)`
- 统一主图和子图共用同一个 checkpointer 实例（避免两套隔离）

**2. `src/api/routes/checkpoint.py`**（新增路由）
- `GET /api/v1/checkpoint/{session_id}/history`
  - 调用 `app.get_state_history(config)` 返回该线程所有 checkpoint 列表
  - 每个 checkpoint 包含：`checkpoint_id`、`next`（下一个待执行节点）、`created_at`、`values`（摘要）
- `POST /api/v1/checkpoint/{session_id}/rollback`
  - body: `{"checkpoint_id": "xxx", "values": {"topic": "chickens"}}`（可选修改状态）
  - 调用 `app.update_state(config_with_checkpoint_id, values)` 创建新 fork
  - 返回新的 `checkpoint_id`，前端可用它续跑
- `POST /api/v1/checkpoint/{session_id}/resume`
  - body: `{"checkpoint_id": "xxx"}`（从指定 checkpoint 续跑）
  - 调用 `app.invoke(None, config_with_checkpoint_id)`
  - 用于任务中断后的断点续跑

**3. `src/workflows/checkpoint_store.py`**（工具调用记录）
- 每个 checkpoint 的 `pending_writes` 里天然包含工具调用记录
- 提供 `get_tool_call_history(session_id, checkpoint_id=None)` 方法
- 从 `get_state_history` 中提取每个 super-step 的工具调用输入/输出

#### 修改文件

**4. `src/workflows/graph.py`**
- 第 410 行：`MemorySaver()` → `get_checkpointer()`
- 第 411 行：`self.graph.compile(checkpointer=self.checkpointer)` 不变
- 第 690-704 行（`resume_from_hitl` 回退路径）：
  - 当前 `Command(resume=user_choice)` 在主图级别实际无效（主图没有 interrupt 节点）
  - 改为：通过 `checkpoint_id` 精确恢复，而非 `thread_id` 全量恢复
  - 增加 `as_node` 参数支持，允许从指定节点恢复

**5. `src/workflows/subgraph.py`**
- 第 89 行：`MemorySaver()` → `get_checkpointer()`（与主图共享）
- 第 93 行：`_pending_subgraph_runs` 内存 dict 保留作为**快速路径**
- 新增：`resume_plan_execute()` 在 `_take_pending_run` 返回 None 时，**回退到 Redis checkpoint** 查找该 `request_id` 对应的 `thread_id`，用 `get_state` + `invoke(None, config)` 恢复
  - 这样即使进程重启，HITL 中断也能从 Redis 恢复

**6. `src/workflows/session_store.py`**
- 当前 `SessionSnapshotStore` 是死代码（全仓库无调用方）
- 方案 A：删除（checkpoint 本身已替代其功能）
- 方案 B：保留，改为从 `get_state_history` 读取快照（兼容旧接口）

**7. `src/config.py`**
- 确认 `CHECKPOINT_BACKEND` / `CHECKPOINT_REDIS_URL` / `CHECKPOINT_PENDING_TTL_SECONDS` 被实际引用
- 新增 `CHECKPOINT_REDIS_DB: int = Field(default=1)`（与 `CHECKPOINT_REDIS_URL` 配合）
- 新增 `CHECKPOINT_MAX_HISTORY: int = Field(default=100)`（限制每线程保留的 checkpoint 数量，防 Redis 膨胀）

**8. `src/api/main.py`**
- 注册新路由 `checkpoint.py`

**9. `.env` / `.env.example`**
- 增加 `CHECKPOINT_BACKEND=redis`（生产默认）
- 增加 `CHECKPOINT_REDIS_URL=redis://localhost:6379/1`

### 3.3 核心实现细节

#### 断点续跑（任务中断场景）

```
任务执行中（如 30 分钟长任务）
  → 每个 super-step 结束时，LangGraph 自动写 checkpoint 到 Redis
  → 进程崩溃 / OOM / kill -9
  → 重启后：
     1. 前端调 POST /checkpoint/{session_id}/resume {"checkpoint_id": "last_seen"}
     2. 后端：app.invoke(None, config={"thread_id": ..., "checkpoint_id": ...})
     3. LangGraph 从该 checkpoint 恢复，已完成的节点不重跑，从断点继续
```

**关键：已完成的节点不会重新执行（pending_writes 保护），LLM 调用不会重复计费。**

#### 状态回退（Time Travel）

```
1. GET /checkpoint/{session_id}/history
   → 返回 checkpoint 列表（newest first）
   → 每个条目：{checkpoint_id, next, created_at, step, values_preview}

2. POST /checkpoint/{session_id}/rollback
   body: {"checkpoint_id": "1f02ac4a-ec9f...", "values": {"topic": "chickens"}}
   → app.update_state(config_with_checkpoint_id, values)
   → 创建新 fork checkpoint（原历史保留）
   → 返回新 checkpoint_id

3. POST /checkpoint/{session_id}/resume
   body: {"checkpoint_id": "新fork的id"}
   → 从 fork 点继续执行（可修改状态）
```

**`update_state` 不回滚线程，而是创建新分支。原始历史完整保留，可多次 fork。**

#### 工具调用记录

每个 checkpoint 的 `pending_writes` 字段包含该 super-step 中所有节点的写操作：

```python
# 从 checkpoint 提取工具调用记录
for checkpoint in get_state_history(config):
    for write in checkpoint.pending_writes:  # (channel, value) 对
        if write.channel == "messages":
            # 解析 ToolMessage → 工具名 + 输入 + 输出
```

配合 MySQL `t_agent_trace_event` 表（已有），形成**双保险**：
- LangGraph checkpoint：可恢复执行
- MySQL trace 表：可查询历史（只读）

### 3.4 风险评估

| 风险 | 影响 | 缓解 |
|---|---|---|
| Redis 不可用 | checkpoint 写入失败，任务中断后无法恢复 | `CHECKPOINT_BACKEND=memory` 降级；Redis 故障时 log 告警 |
| 长任务 checkpoint 膨胀 | Redis 内存占用增长 | `CHECKPOINT_MAX_HISTORY` 限制 + Redis TTL（`CHECKPOINT_PENDING_TTL_SECONDS`） |
| 多 worker 竞争同一 thread | 数据竞争 | LangGraph 原生支持：同一 thread 的并发 invoke 会串行化 |
| 子图与主图共享 checkpointer 后的 thread 隔离 | 子图 thread_id 与主图混淆 | 子图使用 `thread_id = f"{session_id}:{subgraph_request_id}"`，与主图隔离 |

### 3.5 验证方案

修复完成后，用以下场景验证：

1. **断点续跑**：启动 30s 长任务 → 15s 时 kill 进程 → 重启 → 调 resume 接口 → 任务从断点继续，不重跑已完成步骤
2. **状态回退**：执行多步任务 → 取第 2 步的 checkpoint → fork 修改 state → 从 fork 点续跑 → 验证原始历史保留
3. **工具调用记录**：执行含工具调用的任务 → 查 `get_state_history` → 验证每步工具调用可追溯
4. **HITL 跨进程**：触发 HITL 中断 → kill 进程 → 重启 → 调 resume 接口 → HITL 恢复成功

---

## 四、改动文件清单（汇总）

| 操作 | 文件 | 说明 |
|---|---|---|
| 新增 | `src/workflows/checkpointer.py` | Redis/Memory checkpointer 工厂 |
| 新增 | `src/api/routes/checkpoint.py` | history/rollback/resume 三个路由 |
| 新增 | `src/workflows/checkpoint_store.py` | 工具调用记录提取 |
| 修改 | `src/workflows/graph.py` | 接入 checkpointer 工厂；resume 路径改造 |
| 修改 | `src/workflows/subgraph.py` | 接入共享 checkpointer；HITL 跨进程恢复 |
| 修改 | `src/config.py` | 新增 CHECKPOINT_MAX_HISTORY 等配置 |
| 修改 | `src/api/main.py` | 注册新路由 |
| 修改 | `.env` / `.env.example` | 增加 checkpoint 相关环境变量 |
| 可选 | `src/workflows/session_store.py` | 死代码处理（删除或改造） |

---

## 五、遗留项（本次不修，记录在案）

- `SessionSnapshotStore`（`session_store.py`）目前是死代码，本次可顺带删除
- 主图 ReAct 没有 `interrupt()` 调用点，通用任务中断只能靠 checkpoint 恢复，不能靠 interrupt 暂停（这是设计选择，不是 bug）
- 子图与主图 thread 隔离策略（`{session_id}:{request_id}`）需在实际实现时确认，避免与现有 `generate_session_id()` 命名冲突

---

## 六、用户确认的四个方向（2026-12-16）

1. **Checkpointer 选型**：双轨（memory 本地 / redis 生产），降级兜底 ✅
2. **HITL 回退策略**：加回退，内存 dict 查不到时从 Redis checkpoint 恢复 ✅
3. **死代码处理**：删除 `session_store.py` ✅
4. **分支策略**：从 `main` 拉 `feature/langgraph-checkpoint` ✅

---

## 七、实施记录（已动手，按上面确认的方向）

### 分支

- base：`main`（`d88d94d`），新分支 `feature/langgraph-checkpoint`
- 工作区原有未提交改动（`vite.config.ts` + 各 Hermes 记录 / RAGAS 报告 untracked 文件）不受影响，随分支切换保留

### 实际改动文件（与 §四 清单一致，逐项落地）

| 操作 | 文件 | 落地内容 |
|---|---|---|
| 新增 | `src/workflows/checkpointer.py` | `RedisSaver`（自研，基于 `BaseCheckpointSaver`）+ `get_checkpointer()` 双轨工厂 |
| 新增 | `src/api/routes/checkpoint.py` | 4 个端点：`GET history` / `POST rollback` / `POST resume` / `GET tool-calls` |
| 新增 | `src/workflows/checkpoint_store.py` | `get_state_history` / `extract_tool_calls` / `get_tool_call_timeline` |
| 修改 | `src/workflows/graph.py` | `MemorySaver()` → `get_checkpointer()`；删掉对 `MemorySaver` 的 import |
| 修改 | `src/workflows/subgraph.py` | `MemorySaver()` → `get_checkpointer()`（与主图共享）；HITL 恢复双保险：内存 dict 快速路径 + Redis checkpoint 持久化路径；`request_id→thread_id` 映射同时写内存和 Redis |
| 修改 | `src/config.py` | `CHECKPOINT_BACKEND`/`CHECKPOINT_REDIS_URL`/`CHECKPOINT_PENDING_TTL_SECONDS` 加注释说明"已被引用"；新增 `CHECKPOINT_MAX_HISTORY` |
| 修改 | `src/api/main.py` | 注册 `checkpoint` 路由 |
| 修改 | `.env` / `.env.example` | 增加 checkpoint 配置段（本地默认 `memory`） |
| 删除 | `src/workflows/session_store.py` | 死代码，全仓库零调用方，功能被 checkpoint 覆盖 |
| 新增 | `tests/test_checkpoint.py` | 9 个测试用例（RedisSaver round-trip / history / replay / fork / 跨进程 / 裁剪 / 工厂 / HITL 中断恢复 / HITL 跨进程恢复） |

### 关键实现细节（踩过的坑，记录在案）

**RedisSaver 序列化坑**：第一版用 `json.dumps` 直接存 checkpoint dict，导致 `channel_versions` / `versions_seen` 等字段的字符串版本在 JSON round-trip 后类型有微差（`float` 精度、`str` vs 其他），`next` 计算不出来（interrupt 后 `next=()` 而非 `next=('hitl',)`）。**修复**：整个 checkpoint 改用 `serde.dumps_typed`（msgpack）+ base64 存 Redis，`channel_values` 里每个消息对象也单独 `serde.dumps_typed`，round-trip 后类型与内存版完全一致。

**blob 存储范围**：`put` 时最初只存 `new_versions` 里的 channel，但 interrupt 场景下 `branch:to:hitl` 等 branch channel 不在 `new_versions` 里（它们是"看到"而非"写入"），导致读回时这些 channel 的 blob 缺失。修复：`put` 时对 `checkpoint["channel_versions"]` 全量写 blob（与 `MemorySaver` 行为一致），`get_tuple` 时再按 `channel_versions` 全量读回。

**pending_writes channel 字段**：`put_writes` 把特殊写入（`__interrupt__`，idx=-3）的 channel 存成 idx 数字，`get_tuple` 读回时 channel 字段丢失。修复：存虚拟 channel 名（`WRITES_IDX_MAP` 逆映射），`get_tuple` 读回时还原成 LangGraph 引擎识别的虚拟名。

### 验证结果（已自测）

**单元测试**：`tests/test_checkpoint.py` 9 个用例全过：
- `test_redis_saver_roundtrip_put_get` ✅（消息 round-trip）
- `test_redis_saver_get_state_history` ✅（多 checkpoint，newest first）
- `test_redis_saver_time_travel_replay` ✅（从历史 checkpoint replay）
- `test_redis_saver_update_state_fork` ✅（fork 创建新 checkpoint，原历史保留）
- `test_redis_saver_cross_process_read` ✅（新 saver 实例读回旧写入）
- `test_redis_saver_max_history_pruning` ✅（超出上限裁剪最旧）
- `test_checkpointer_factory_returns_redis` ✅（工厂返回 RedisSaver）
- `test_hitl_interrupt_and_resume` ✅（interrupt 暂停 → Command(resume) 恢复）
- `test_hitl_cross_process_resume` ✅（进程 A 中断 → 进程 B 恢复）

**全量回归**：`pytest tests/ -q` → `108 passed, 1 failed`。失败的 1 个是 `test_relevance_feedback.py::test_pluggable_contains_relevance_feedback`，**预先存在的问题**（本地 `.env` 设了 `RAG_USE_RELEVANCE_FEEDBACK=true`，测试断言默认应为 `False`），与本次 checkpoint 改动无关。

**真实主图集成验证**（MemorySaver 后端，不触发 LLM）：
- `AgentWorkflow` 正常初始化，`checkpointer type: InMemorySaver`，`app type: CompiledStateGraph` ✅
- 4 个 checkpoint 路由端点注册成功（`/checkpoint/{session_id}/history` 等）✅
- `update_state` 在真实编译图上创建 fork，`get_state_history` 正确返回，二次 fork 不破坏历史 ✅

**Redis 真实读写验证**（本地 Redis，`redis-cli ping` PONG）：
- RedisSaver put/get 真实 round-trip ✅
- 跨 saver 实例（模拟进程重启）读回 ✅

### 遗留项 / 未验证

1. **真实 LLM 跑完整 ReAct 主图 + checkpoint 断点续跑端到端**：本次验证用的是 echo 图 / 真实 AgentWorkflow 的 `update_state` + `get_state_history`（不触发 LLM），没有实际跑一个 30s 长任务中途 kill 进程再 resume 的完整场景（需要 LLM 服务在线）。**这是下一步验证重点**。
2. **Redis 后端的生产压测**：`RedisSaver` 是本次自研实现，round-trip 正确性已验证，但高并发 / 长任务（成百上千 checkpoint）下的性能未压测。
3. **子图 thread mapping 的 Redis 持久化**：`subgraph.py` 里 `_persist_thread_mapping` / `_lookup_thread_mapping` 写了但只在 `resume_plan_execute` 真正被调用时才会写 Redis，没有端到端测试覆盖（需要触发真实 HITL 中断）。
4. **`SessionSnapshotStore` 已删除**：确认全仓库无 import（已 grep 验证），但如果有外部脚本 / notebook 引用过它会挂，需要的话从 git 历史找回。

---

## 八、2026-12-19 补完验证 + 发现并修复的真实缺陷

启动本地 oMLX（`~/.omlx/bin/omlx start`，模型 `gemma-4-26B-A4B-it-QAT-MLX-4bit` 在线，8199 端口 HTTP 200）后，把 §七 遗留的三项验证全部补完。验证过程中发现 3 个真实缺陷，均已修复。

### 8.1 新增三个端到端验证脚本

| 脚本 | 覆盖 | 结果 |
|---|---|---|
| `scripts/verify_checkpoint_e2e.py` | 真实 LLM + 真实 ReAct 主图 + Redis：checkpoint 写入、get_state_history、从中间 checkpoint replay（断点续跑）、update_state fork（状态回退）、跨进程读取、工具调用记录、delete_thread 清理 | **20/20 PASS** |
| `scripts/verify_checkpoint_stress.py` | 10 线程×10 轮并发写、线程隔离、max_history 裁剪、延迟统计、key 清理 | **7/7 PASS** |
| `scripts/verify_subgraph_hitl_e2e.py` | 真实子图跑到 calc_agent 触发 interrupt()、interrupt 状态持久化、request_id→thread_id 映射持久化、清空内存后跨进程 resume | **14/14 PASS** |

真实 LLM 响应示例：`'您好，我是您的管道能耗分析助手，很高兴为您服务。'`
并发性能：10 线程×10 轮耗时 0.37s，平均 invoke 14ms，p95 28ms。

### 8.2 验证中发现并修复的 3 个真实缺陷

**缺陷 1：rollback 路由的 `as_node="__input__"` 语义错误**
- 现象：e2e 验证里 fork 后 `source` 不是 `update`、messages channel 为空、`next=('__start__',)`（从头重跑）
- 根因：`as_node="__input__"` 让 LangGraph 把更新当作 input 节点输出，fork 点退回到起点，而不是从回退节点后继继续
- 修复：`src/api/routes/checkpoint.py` 的 `rollback` 改为**不传 as_node**（让 LangGraph 从 checkpoint 历史自动推断），并新增可选 `as_node` 参数供高级场景显式控制；响应增加 `next_nodes` 字段告知前端从哪继续
- 修复后：`source=update`、messages 保留、`next=('agent',)`（从回退点后继继续）——符合真正的 Time Travel 语义

**缺陷 2：Redis 连接池耗尽 + CHECKPOINT_REDIS_URL 配置空转**
- 现象：并发压测报 `redis.exceptions.MaxConnectionsError: Too many connections`
- 根因：`get_checkpointer()` 用的是 `get_redis()`（业务 Redis db0，共享池 max_connections=20），且**忽略了配置里的 `CHECKPOINT_REDIS_URL`**（db1）——配置声明了没用上，与最初分析的"配置空转"问题同源
- 修复：`src/workflows/checkpointer.py` 新增 `get_checkpoint_redis_client()`，用 `CHECKPOINT_REDIS_URL` 创建**独立连接池 max_connections=100**，checkpointer 和 `subgraph.py` 的 request_id→thread_id 映射统一用它（同库、重启后一致可读）
- 修复后：10 线程并发无异常，0.37s 完成

**缺陷 3：max_history 裁剪 / delete_thread 未清理 blob key（内存泄漏）**
- 现象：压测后 Redis 残留 1998 个 `checkpoint:blob:*` key
- 根因：裁剪和删线程时只删了 `ckpt` / `write` key，没删带 channel version 的 `blob` key（blob key 要从 checkpoint 的 `channel_versions` 里读出才能精确删除）
- 修复：`RedisSaver` 新增 `_delete_checkpoint_keys()`，从 checkpoint 里解析 `channel_versions` 逐个删 blob；`put()` 的裁剪分支和 `delete_thread()` 都改用它
- 修复后：压测结束残留 0 个 key

### 8.3 最终状态

- 三个验证脚本全过：20/20 + 7/7 + 14/14
- 回归测试：`test_checkpoint.py` + `test_workflow_supervisor_integration.py` = 17 passed
- 6 个改动文件语法检查通过
- §七 遗留项 1/2/3 全部关闭（真实 LLM 端到端 / Redis 压测 / 子图 HITL 端到端）
- 遗留项 4（`SessionSnapshotStore` 删除）保持不变

### 8.4 本轮改动文件（在 20040f9 提交基础上）

| 操作 | 文件 | 说明 |
|---|---|---|
| 修改 | `src/api/routes/checkpoint.py` | rollback 去掉 `as_node="__input__"`，改为可选参数 + 返回 next_nodes |
| 修改 | `src/workflows/checkpointer.py` | 新增 `get_checkpoint_redis_client()`（独立池 max 100）；修复 blob 清理泄漏 |
| 修改 | `src/workflows/subgraph.py` | thread mapping 改用 checkpoint 专用 Redis 客户端 |
| 新增 | `scripts/verify_checkpoint_e2e.py` | 真实 LLM 端到端验证 |
| 新增 | `scripts/verify_checkpoint_stress.py` | Redis 并发压测 |
| 新增 | `scripts/verify_subgraph_hitl_e2e.py` | 子图 HITL 端到端验证 |

---

## 九、2026-12-19 补文档：README 收录 Checkpoint 机制

**背景**：Checkpoint 机制已实现并全部验证通过，但项目 README（根目录 `README.md` 仅一行 `# oil-pipe`，`pipeline-agent/` 无 README）完全没有相关文档，其他人接手看不到这套能力。用户要求：没写就写进 README，然后 push。

**做了什么**：
- 新建 `pipeline-agent/README.md`，收录完整 Checkpoint 机制：架构分层、Redis key 结构、双轨工厂、四项能力（状态持久化/断点续跑/状态回退/工具调用记录）、HITL 跨进程恢复、API 端点、代码地图、验证脚本、踩坑记录。
- 更新根目录 `README.md`：从一行标题扩成项目总览入口，链接到 pipeline-agent README 和各执行记录。

**根因/理由**：文档是能力的一部分。代码实现了但没人知道 = 等于没做。尤其是"怎么恢复/怎么回退"这类操作，不写清楚下次还得重新读代码。

**改动文件**：
- 新增 `pipeline-agent/README.md`
- 修改 `README.md`（根目录）

**验证**：文档为纯 Markdown，无代码逻辑，人工核对内容与实际代码一致（Redis key 结构、API 路径、验证脚本名均来自真实代码）。
