# oil-pipe pipeline-agent 智能体架构 + LangGraph Checkpoint + 双模式分析

> 分析对象：`/Users/Admin/Desktop/oil-pipe/pipeline-agent/`
> 核心框架：LangGraph（编译图 + Checkpointer）
> 分析日期：2026-12-19

---

## 一、智能体架构总览（"蓝图"部分）

### 1.1 两层图结构

项目有 **两层 LangGraph 图**，都位于 `src/workflows/`：

| 图 | 文件 | 节点 | 触发方式 | 模式 |
|---|---|---|---|---|
| **ReAct 主图** | `graph.py` → `create_react_graph()` | 2 节点（agent + tools） | 每次 `/chat` 请求 | 一般模式 |
| **Plan-and-Execute 子图** | `subgraph.py` → `_create_plan_execute_subgraph()` | 10 节点 | LLM 调 `plan_complex_task` 工具时进入 | 计划模式 |

### 1.2 主图（ReAct 模式）节点流程

```
START → agent → tools_condition → tools → agent（循环）
                              ↘ END（结束）
```

- **agent 节点**：接收全部历史消息 → 动态工具搜索（`_select_active_tools`）→ LLM 决定是直接回复还是调工具
- **tools 节点**：`ToolNode`，执行 LLM 选出的工具调用
- **tools_condition**：如果 LLM 返回了 tool_calls → 走 tools；否则 → END
- 无硬编码路由，所有决策由 LLM 自主完成

### 1.3 子图（Plan-and-Execute 模式）节点流程

```
planner → executor → route_to_agent → [data_agent | calc_agent | knowledge_agent | graph_agent]
                                                       ↓
                                                step_evaluator
                                                       ↓
                          ┌──→ reflexion → (executor | planner | synthesizer)
                          ├──→ hitl_check → (executor | planner | synthesizer)
                          └──→ synthesizer → END
```

10 个节点：
1. **planner**：LLM 生成执行计划（步骤列表 + 依赖关系）
2. **executor**：按计划取当前步骤，路由到对应 agent
3. **data_agent / calc_agent / knowledge_agent / graph_agent**：四个专业 agent 执行具体任务
4. **step_evaluator**：评估步骤结果（成功/失败/需人工确认）
5. **reflexion**：失败时生成反思 + 修改策略
6. **hitl_check**：人工确认门控（`interrupt()` 暂停子图等用户选择）
7. **synthesizer**：汇总所有步骤结果，生成最终回复

### 1.4 状态管理

- **主图**：使用 `MessagesState`（LangGraph 内置），只跟踪消息列表
- **子图**：使用自定义 `AgentState`（`src/models/state.py`），包含：
  - 消息、计划步骤、当前步索引、反思记忆
  - HITL 中断状态（`hitl_pending` / `hitl_request` / `hitl_response`）
  - 可观测性（trace_id、token_usage、工具调用计数）
  - 遗留兼容字段（intent、sub_tasks、project_data 等）

### 1.5 智能体角色分工

| 角色 | 文件 | 职责 |
|---|---|---|
| **Planner** | `src/agents/planner.py` | LLM 生成/重新规划执行计划，含闲聊前置检测、fallback 规则计划 |
| **Supervisor** | `src/agents/supervisor.py` | 意图分析、子任务创建、路由决策、最终合成 |
| **Data Agent** | `src/agents/data_agent.py` | 查询项目/管道/泵站/油品数据 |
| **Calc Agent** | `src/agents/calc_agent.py` | 水力计算、优化 |
| **Knowledge Agent** | `src/agents/knowledge_agent.py` | 知识库检索 + RAG |
| **Graph Agent** | `src/agents/graph_agent.py` | 知识图谱因果推理 |
| **Reflexion** | `src/agents/reflexion.py` | 失败反思 + 策略修正 |

---

## 二、LangGraph Checkpoint 机制（核心）

### 2.1 Checkpoint 是什么

LangGraph 的 Checkpoint 是**每个 super-step（节点执行完毕）后的完整状态快照**。它记录了：

- **channel_values**：图状态中所有 channel 的当前值（消息、计划、变量等）
- **channel_versions**：每个 channel 的版本号
- **metadata**：步骤编号、来源节点、时间戳
- **parent_id**：前一个 checkpoint 的 ID（形成链式历史）
- **pending_writes**：本 super-step 中尚未"消费"的写操作（工具调用结果等）

### 2.2 Checkpoint 在 LangGraph 里发挥什么作用

| 能力 | 说明 | 本项目实现 |
|---|---|---|
| **断点续跑** | 进程崩溃/重启后，从最后一个 checkpoint 恢复，已完成节点不重跑 | `RedisSaver` + `app.invoke(None, config)` |
| **状态回退（Time Travel）** | 在任意历史 checkpoint 创建 fork，修改状态后从 fork 点续跑 | `app.update_state(config, values)` |
| **HITL 中断恢复** | `interrupt()` 暂停图，用户确认后 `Command(resume)` 恢复 | 子图 `hitl_check` 节点 |
| **跨进程共享** | 多 worker 共享同一 checkpointer，线程状态不丢失 | 主图+子图共用 `RedisSaver` 实例 |
| **工具调用记录** | 每个 checkpoint 的 `pending_writes` 包含该步工具调用输入/输出 | `checkpoint_store.py` 提取 |
| **历史追溯** | `get_state_history` 返回线程所有 checkpoint 链 | 4 个 API 路由端点 |

### 2.3 本项目 Checkpoint 实现细节

**文件：`src/workflows/checkpointer.py`（482 行）**

双轨工厂设计：

```
CHECKPOINT_BACKEND=redis → RedisSaver（生产，进程重启可恢复，多 worker 共享）
CHECKPOINT_BACKEND=memory → MemorySaver（本地开发，零依赖）
Redis 连接失败 → 自动降级 MemorySaver（主链路不中断）
```

**RedisSaver 存储结构**（Redis keys）：

```
checkpoint:ckpt:{thread}:{ns}:{ckpt_id}    → JSON {cp, meta, parent}
checkpoint:blob:{thread}:{ns}:{ch}:{ver}   → JSON {"t":..., "b":...}
checkpoint:write:{thread}:{ns}:{ckpt_id}   → JSON list of [task_id, idx, serialized]
checkpoint:idx:{thread}:{ns}              → list（时间顺序，UUID6 单调递增）
checkpoint:meta:{thread}                 → JSON list of namespace 字符串
```

**关键设计决策**：
- 用 Redis list（非 zset）做线程内索引：UUID6 单调递增，插入顺序=时间顺序
- 序列化用 `serde.dumps_typed`（msgpack）+ base64，保证消息对象类型无损 round-trip
- `max_history` 裁剪：超出上限 LTRIM 最旧 checkpoint
- TTL：`CHECKPOINT_PENDING_TTL_SECONDS`（默认 1800s），超时自动清除

**thread_id 命名规范**（主图/子图隔离）：
- 主图：`session_id`
- 子图：`subgraph:{session_id}`

### 2.4 Checkpoint 在子图 HITL 中断中的具体流程

```
1. 子图执行到 hitl_check 节点
2. 节点调用 LangGraph 的 interrupt(hitl_request) → 图暂停
3. 引擎自动将当前状态写入 checkpoint（Redis）
4. run_plan_execute() 检测到 state.next 非空 + interrupt 值存在
5. 缓存 request_id → (app, config) 到内存（快速路径）
6. 同时写 request_id → thread_id 到 Redis（持久化路径）
7. 返回 "[HITL_WAITING]{json}" 给主图

用户确认后：
8. resume_plan_execute(request_id, user_choice)
9. 快速路径：内存缓存命中 → app.invoke(Command(resume=user_choice), config)
10. 持久化路径（进程重启后）：从 Redis 查 thread_id → 构建 config → 同样 invoke
11. LangGraph 从 checkpoint 恢复，hitl_check 节点拿到 resume 值继续执行
```

---

## 三、LangGraph 两个模式对比

### 3.1 一般模式（ReAct 循环）

**文件**：`graph.py` → `create_react_graph()`

**核心特征**：
- LLM 每轮自主决策：直接回复 or 调工具
- 工具执行后回到 agent 节点，LLM 看到结果再决定下一步
- 循环直到 LLM 不再调用工具（tools_condition → END）
- 无预定义计划，完全靠 LLM 的 tool-calling 能力

**适用场景**：
- 简单查询（"查一下 XX 泵站的流量"）
- 单工具调用（"计算雷诺数"）
- 对话闲聊（LLM 直接回复，不进工具循环）

**Checkpoint 作用**：
- 多轮对话历史持久化（同一 session_id 的 messages 自动累积）
- 进程重启后用户接着聊，上下文不丢

**限制**：
- 无法处理需要多步协调的复杂任务（LLM 可能遗忘前面的步骤）
- 没有显式的"计划-执行-验证"循环
- 中途崩溃 = 整轮丢失（有 checkpoint 后可以从断点续跑）

### 3.2 计划模式（Plan-and-Execute）

**文件**：`subgraph.py` → `_create_plan_execute_subgraph()`

**核心特征**：
- **先规划后执行**：Planner LLM 一次性生成完整执行计划（步骤 + 依赖 + 分配 agent）
- **逐步执行 + 评估**：每个步骤执行后由 step_evaluator 判断成功/失败
- **反思机制**：失败步骤触发 reflexion 节点，生成教训 + 修改策略
- **重规划**：reflexion 可以路由回 planner（重新规划剩余步骤）或 executor（重试当前步）
- **人工门控**：hitl_check 节点在关键决策点暂停等用户确认
- **有界执行**：max_iterations=10, max_retries_per_step=2，防止无限循环

**触发方式**：
- 主图 ReAct 中 LLM 判断任务复杂 → 调用 `plan_complex_task` 工具
- 该工具实际是 `run_plan_execute(task_description)` 的包装
- 子图完成后结果回到主图作为工具输出

**Checkpoint 作用**：
- 10 个节点 × 多轮迭代 = 大量中间状态，checkpoint 保证每步可追溯
- HITL 中断后进程重启，checkpoint 让恢复成为可能
- Time Travel：某步执行结果不满意，fork 回该步修改参数重跑

**适用场景**：
- 多专业 agent 协作（查数据 → 计算 → 因果推理 → 综合）
- 需要人工确认的关键决策（"这个处置方案是否执行？"）
- 长任务容错（30 分钟任务中途崩溃，从断点继续）

### 3.3 两模式协作关系

```
用户输入
   ↓
主图 ReAct（一般模式）
   ↓ LLM 判断复杂度
   ├── 简单 → 直接工具调用 → 回复
   └── 复杂 → 调 plan_complex_task 工具
                    ↓
              子图 Plan-and-Execute（计划模式）
                    ↓ 完成/中断
              结果回到主图 → 最终合成 → 回复用户
```

主图是**调度层**，子图是**执行层**。主图通过工具调用触发子图，子图通过工具返回值与主图通信。

---

## 四、已实现 vs 遗留项

### 已实现（代码在仓库中）

- ✅ RedisSaver 自研实现（`checkpointer.py`）
- ✅ 双轨工厂（memory/redis + 降级兜底）
- ✅ 主图/子图共享 checkpointer 实例
- ✅ 子图 HITL 双保险恢复（内存 + Redis checkpoint）
- ✅ 4 个 checkpoint API 路由（history/rollback/resume/tool-calls）
- ✅ 9 个单元测试（round-trip/history/replay/fork/跨进程/裁剪/工厂/HITL）
- ✅ `CHECKPOINT_MAX_HISTORY` 裁剪机制
- ✅ 子图 thread mapping 的 Redis 持久化（`_persist_thread_mapping`）

### 遗留 / 未验证

- ⚠️ 真实 LLM 跑完整 30s 长任务中途 kill → resume 端到端（需 LLM 在线）
- ⚠️ Redis 高并发压测（自研 RedisSaver 性能未量化）
- ⚠️ 子图 HITL 跨进程恢复的端到端测试（需触发真实 interrupt）
- ℹ️ 主图 ReAct 没有 `interrupt()` 调用点（设计选择：ReAct 靠 checkpoint 续跑，不靠 interrupt）

---

## 五、关于"蓝挂"的说明

任务中提到"蓝挂部分"——在当前代码库中未找到名为"蓝挂"的模块或术语。可能的解释：

1. **语音/输入误差**：可能指"蓝图"（架构设计图）——已覆盖在第一部分
2. **蓝绿部署**（blue-green deployment）：项目 Docker 配置（`docker-compose.full.yml`）中未见蓝绿部署策略，后端服务用 Spring Cloud + 直接端口映射
3. **特定业务术语**：如管道行业的某个专业概念，需用户确认

如"蓝挂"指其他含义，请补充说明，我可以针对性深入。

---

## 六、参考官方文档要点（LangGraph Persistence）

根据 LangGraph 官方文档（`langchain-ai.github.io/langgraph/concepts/persistence/`）：

- **Checkpointer vs Store**：
  - Checkpointer = 保存**线程内**执行状态（同 session 的多轮对话/长任务）
  - Store = 保存**跨线程**的长期记忆（用户偏好、历史摘要等）
  - 本项目：Checkpointer（Redis）+ 长期记忆（`memory/long_term.py` 用 Redis 另一组 key）

- **两种持久化粒度**：
  - `before`：节点执行前保存（当前节点还没跑）
  - `after`：节点执行后保存（已完成）
  - 本项目用默认