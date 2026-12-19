# Pipeline Agent（管道能耗智能体）

Python AI 服务：FastAPI + LangGraph + RAG，默认端口 8100（本地 demo 用 8101）。

```bash
pip install -r requirements.txt
python main.py
# 或 uvicorn src.api.main:app --host 0.0.0.0 --port 8100
```

---

## LangGraph Checkpoint 机制

本项目 ReAct 主图 + Plan-and-Execute 子图均接入了完整的 LangGraph Checkpoint 能力：
**状态快照持久化、任务中断后的断点续跑、状态回退（Time Travel）、工具调用记录留存**。

### 架构分层

| 层 | 文件 | 职责 |
|---|---|---|
| 工厂 | `src/workflows/checkpointer.py` | Redis（生产）/ Memory（本地）双轨；Redis 失败自动降级 |
| 存储 | Redis `checkpoint:*`（db1，独立池 max 100） | 每个 super-step 的快照，进程重启不丢 |
| 能力 | `src/api/routes/checkpoint.py` | 4 个 HTTP 端点：history / rollback / resume / tool-calls |
| 提取 | `src/workflows/checkpoint_store.py` | 从 checkpoint 抽状态历史与工具调用时间线 |
| 恢复 | `src/workflows/subgraph.py` | HITL 中断 + 跨进程恢复 |

主图和子图**共用同一个 checkpointer 实例**，靠 thread_id 前缀隔离：

- 主图（ReAct）：`thread_id = session_id`
- 子图（Plan-and-Execute）：`thread_id = subgraph:{session_id}`

### 配置（`.env`）

```ini
CHECKPOINT_BACKEND=redis          # memory=本地零依赖；redis=生产持久化（重启可恢复）
CHECKPOINT_REDIS_URL=redis://localhost:6379/1   # checkpoint 专用库，与业务 Redis(db0) 分离
CHECKPOINT_PENDING_TTL_SECONDS=1800             # checkpoint key 的 TTL（秒）
CHECKPOINT_MAX_HISTORY=200                      # 每线程最多保留的 checkpoint 数
```

> `CHECKPOINT_BACKEND=redis` 且 Redis 连不上时，自动降级为 MemorySaver 并打告警日志，
> 主对话链路不受影响（只是该次运行不具备跨进程恢复能力）。

### Checkpoint 何时产生

LangGraph 在**每个 super-step 边界**自动写快照，业务代码无需介入。一次 `START → agent → END` 会产生 3 个 checkpoint：

```
step=-1  source=input   next=('__start__',)   ← 输入快照
step= 0  source=loop    next=('agent',)       ← agent 待执行
step= 1  source=loop    next=()               ← 完成
```

`parent` 把它们串成链，`next` 非空 = 未完成，`next=()` = 已结束——这是断点续跑能定位的依据。

### Redis 存储结构

```
checkpoint:ckpt:{thread}:{ns}:{ckpt_id}      快照本体（msgpack+base64）+ 元数据 + parent
checkpoint:blob:{thread}:{ns}:{ch}:{ver}     每个 channel 每个版本的值
checkpoint:write:{thread}:{ns}:{ckpt_id}     本 step 的 pending_writes
checkpoint:idx:{thread}:{ns}                 checkpoint id 列表（插入顺序 = 时间顺序）
checkpoint:meta:{thread}                     该 thread 有哪些 namespace
```

设计要点：

- **本体用 serde(msgpack)+base64**，不是裸 JSON——`channel_values` 里是 LangChain Message 对象，
  裸 JSON round-trip 会丢类型，导致 `next` 算不出来。
- **索引用 list 不用 zset**——checkpoint id 是 UUID6（单调递增），插入顺序即时间顺序，
  避开 zset 分数装不下字符串 UUID 的问题。
- **TTL + 上限裁剪**：所有 key 带 TTL；超出 `CHECKPOINT_MAX_HISTORY` 时从头部裁最旧的，
  裁剪/删线程时连 blob key 一起删（否则内存泄漏）。

### 四项能力怎么用

#### 1) 状态持久化

引擎每个 super-step 自动 `put()`，无需业务感知。

#### 2) 断点续跑（任务中断，非弹窗）

```python
app.invoke(None, config={"configurable": {"thread_id": session_id,
                                          "checkpoint_id": 断点id}})
```

传 `None` = 不注入新输入，从指定 checkpoint 恢复。已完成节点靠 `pending_writes`
保护不重跑，从 `next` 指向的节点继续——LLM 调用不重复计费。

#### 3) 状态回退（Time Travel）

```bash
# 1. 列出该线程所有 checkpoint（newest first）
GET /api/v1/checkpoint/{session_id}/history

# 2. 在指定 checkpoint 上创建 fork（可改 state）
POST /api/v1/checkpoint/{session_id}/rollback
{"checkpoint_id": "xxx", "values": {"messages": [...]}}

# 3. 从 fork 点继续
POST /api/v1/checkpoint/{session_id}/resume
{"checkpoint_id": "新fork的id"}
```

`update_state` **不是回滚线程，而是开新分支**：原历史完整保留，可多次 fork。
不传 `as_node` 时 LangGraph 自动推断，`next` 指向原节点后继（"从回退点继续"）；
若传 `as_node="__input__"` 则会从头重跑，只在想完全重跑时才用。

#### 4) 工具调用记录

```bash
GET /api/v1/checkpoint/{session_id}/tool-calls
```

从各 checkpoint 的 `pending_writes` / `messages` 抽取工具名、入参、输出预览，
配合 MySQL `t_agent_trace_event` 表形成双保险：checkpoint 用于恢复执行，MySQL 表用于查询历史。

### HITL 跨进程恢复（子图特有）

子图 `hitl_check_node`（`src/workflows/nodes.py`）在方案多选/有风险时调 `interrupt()` 暂停，
恢复走两级映射：

```
内存 dict _pending_subgraph_runs（快速路径）
   ↓ 查不到（进程重启 / 多 worker）
Redis: subgraph:thread_map:{request_id} → thread_id（持久化路径）
   ↓
app.invoke(Command(resume=user_choice), config)
```

即使清空内存缓存，仍能跨进程恢复。注意 resume 时 `interrupt()` 所在节点会重新执行
并从 `interrupt()` 返回值拿到用户选择——这是 LangGraph 预期行为。

### 代码地图

| 想看什么 | 文件 |
|---|---|
| RedisSaver 实现 / 双轨工厂 / key 结构 | `src/workflows/checkpointer.py` |
| 4 个 API 端点 | `src/api/routes/checkpoint.py` |
| 历史读取 / 工具调用提取 | `src/workflows/checkpoint_store.py` |
| HITL 中断与跨进程恢复 | `src/workflows/subgraph.py`、`src/workflows/nodes.py` |
| 主图接入点 | `src/workflows/graph.py` |

### 验证脚本

本地需 Redis 在线；端到端脚本还需 oMLX 在线（`~/.omlx/bin/omlx start`）且 `.env` 模型名匹配。

```bash
.venv/bin/python3 -m pytest tests/test_checkpoint.py -q        # 9 个单元测试
.venv/bin/python3 scripts/verify_checkpoint_e2e.py              # 真实 LLM + 真实主图，20/20
.venv/bin/python3 scripts/verify_checkpoint_stress.py           # 10 线程并发压测，7/7
.venv/bin/python3 scripts/verify_subgraph_hitl_e2e.py           # 子图 HITL 跨进程，14/14
```

详细的分析、踩坑与验证记录见仓库根目录：
`Hermes执行记录-2026-12-16-LangGraph-Checkpoint完整性分析与修复方案.md`。

---

## 其他文档

- `SKILL_MCP_MIGRATION_STATUS.md` — Skill + MCP + Workflow 架构迁移状态
- `ENRICH反馈闭环与评测方法论报告.md`、`RAGAS评测*.md` — RAG 评测
- `KNOWLEDGE_BASE_STAGE0.md`、`优化后RAG交互方案.md` — 知识库与检索方案
