# 管道能耗分析系统（oil-pipe）

面向原油管道输送场景的**水力计算 + 泵组优化 + 知识智能问答**一体化平台。后端采用 Java Spring Cloud Alibaba 微服务，AI 侧采用 Python FastAPI + LangChain/LangGraph 智能体服务，前端为 React（Vite）。

> 本文档聚焦两个核心：**智能体框架**（`pipeline-agent/src/workflows`、`src/agents`、`src/skills`、`src/mcp`）与 **RAG / Graph RAG**（`pipeline-agent/src/rag`、`src/knowledge_graph`），并记录了近期对检索链路的关键改造。

---

## 1. 系统全景

| 组件 | 端口 | 职责 |
|------|------|------|
| `pipeline-gateway` | 8080 | API 网关，Sa-Token 鉴权过滤器 |
| `pipeline-auth` | 9200 | 认证（Sa-Token + Redis 分布式会话） |
| `pipeline-system` | 9300 | 用户、角色管理 |
| `pipeline-data` | 9400 | 项目 / 管道 / 泵站 / 油品属性 CRUD |
| `pipeline-calculation` | 9500 | 水力分析与泵组优化引擎（BigDecimal 精度） |
| `pipeline-agent` | 8100 | FastAPI 智能体：RAG 问答、知识图谱、工具编排 |
| `pipeline-react` | 5173 | 前端：对话 / 知识库中枢 / 图谱看板 / 智能报告 |

存储层：MySQL 8、Redis 7、Milvus（向量）、MinIO、本地知识库目录 `pipeline-agent/knowledge_base`。

```
用户 ──▶ pipeline-react ──▶ pipeline-gateway ──▶ 业务微服务（data / calculation / auth）
                │
                └──────────────────────────────▶ pipeline-agent:8100
                                                   ├─ LangGraph 智能体（ReAct 主图 + Plan&Execute 子图）
                                                   ├─ RAG Pipeline（Self-RAG / 混合检索 / Graph RAG）
                                                   └─ MCP Hub（database / calculation / knowledge）
```

---

## 2. 智能体框架

代码位置：`pipeline-agent/src/workflows/`、`src/agents/`、`src/skills/`、`src/mcp/`、`src/tools/`。

### 2.1 主链路：LLM 自主决策的 ReAct 图

当前主图是**单节点 ReAct 循环**，不再有硬编码意图路由或规则拦截（`src/workflows/graph.py:1`、`src/workflows/graph.py:336`）：

```
START ──▶ agent ──▶ tools_condition ──▶ tools ──▶ agent（循环）
                              └──────────────────────▶ END
```

- `agent_node`（`src/workflows/graph.py:307`）：每次请求都把用户输入交给带工具的 LLM，由模型自主决定直接回答还是调用工具；系统提示来自可外置的 Skill `chat-orchestrator`。
- `ToolNode` 执行工具调用，结果回灌消息列表形成多轮工具链。
- 会话由 `MemorySaver` + `thread_id=session_id` 提供多轮上下文；`invoke` / `ainvoke` 为普通调用，`astream` 用 `astream_events(version="v2")` 输出 `token / tool_start / tool_end / done` 等事件流。
- 最终回答用更强模型做一次 `_synthesize_final_response`（`src/workflows/graph.py:229`）；若模型本轮完全没调工具但检索分数很高，`_maybe_apply_knowledge_fallback`（`src/workflows/graph.py:262`）会用知识库答案兜底。
- 报告内嵌问答走独立的证据受限链路 `answer_report_question`（`src/workflows/graph.py:403`），避免把报告 JSON 里的“计算/压力”误判成新计算任务。

### 2.2 动态工具选择 + Skill + MCP

- **动态工具选择**（`_select_active_tools`，`src/workflows/graph.py:118`）：`TOOL_SEARCH_ENABLED` 开启时，按查询对工具注册表做向量打分，取 top-k 动态注入 `bind_tools`；`query_database`、`search_knowledge_base` 常驻，低分时会兜底放行，避免无工具可用。
- **工具集**（`src/tools/agent_tools.py:127`）：`query_database`、`hydraulic_calculation`、`search_knowledge_base`、`query_fault_cause`、`query_standards`、`query_equipment_chain`、`run_sensitivity_analysis`、`plan_complex_task`、`process_long_document`。
- **MCP Hub**（`src/mcp/`）：内置 `database-mcp`、`calculation-mcp`、`knowledge-mcp` 三个服务，工具经 `src/tools/mcp_langchain_adapter.py` 适配成 LangChain 工具；缺失的工具回退到本地实现。
- **Skill 系统**（`src/skills/`）：提示词以 `definitions/<name>/manifest.toml + system.md/task.md` 形式外置，`SkillRuntime` 按名称装载，覆盖 supervisor / planner / reflexion / graph-reasoning / hydraulic-calc / knowledge-qa 等角色。

### 2.3 复杂任务：Plan-and-Execute 子图

仅当 LLM 调用 `plan_complex_task` 时进入（`src/workflows/subgraph.py:36`）：

```
planner ─▶ executor ─▶ {data_agent | calc_agent | knowledge_agent | graph_agent}
                          └─▶ step_evaluator ─▶ {reflexion | hitl_check | synthesizer}
                                                   reflexion ─▶ executor / planner / synthesizer
                                                   hitl_check ─▶ executor / planner / synthesizer
```

- **Planner**：把任务拆成带依赖的 `PlanStep`（`src/models/state.py:43`）。
- **Executor / 四个领域 Agent**：`data_agent`、`calc_agent`、`knowledge_agent`、`graph_agent` 分工具执行。
- **StepEvaluator + Reflexion**：步骤失败写入 `reflexion_memories`（失败原因 / 教训 / 修正方案），按 `max_retries_per_step` 重试或触发 replan。
- **HITL**：低置信度时中断等待人工选择，`request_id` 桥接恢复（主图 `resume_from_hitl`，`src/workflows/graph.py:579`）。
- **Synthesizer**：汇总各步结果输出最终答案。

### 2.4 状态、记忆与可观测性

- 统一状态 `AgentState`（`src/models/state.py:69`）兼容新旧字段：消息、计划、Reflexion 记忆、HITL、trace/token 统计，以及意图、知识上下文、执行轨迹等。
- 长期/会话记忆：`src/memory/`；可观测性：`src/observability/`（tracer、events、metrics、store）。
- API 路由（`src/api/main.py:15`）：`/api/v1/{health,chat,knowledge,trace,graph,report}`、`/api/v2/{chat,mcp}`；鉴权中间件在非 DEBUG 模式启用。

---

## 3. RAG 系统

代码位置：`pipeline-agent/src/rag/`、`src/knowledge_graph/`。

### 3.1 索引构建

- 文档入库：`src/rag/knowledge_registry.py` 管理上传、元数据 sidecar、回收站与稀疏索引增量刷新（revision 机制）。
- 分块：`src/rag/contextual_chunker.py` 支持 semantic / fixed / sentence，默认 `512 / overlap 50`，可选 contextual chunk 与 HyDE 假想问题（`HYPE_QUESTIONS_PER_CHUNK=3`）。
- 向量化：`text-embedding-v3`（1024 维，API）或本地 MiniLM（384 维，社区摘要）；Milvus 集合 `pipeline_knowledge`。
- 稀疏索引：BM25 本地索引，与稠密向量并行维护，文档增删时按 revision 自动重建。

### 3.2 检索主流程 `RAGPipeline.retrieve()`（`src/rag/pipeline.py:369`）

```
Self-RAG 决策 ─▶ 查询改写 ─▶ 检索前 hooks ─▶ 路由规划
   ─▶ [hybrid | graph | database] Agentic 循环（逐步评估质量，达标即停）
   ─▶ CRAG 质量评估 ─▶ 上下文/来源构建 ─▶ ENRICH 相关性反馈 ─▶ RAGResponse
```

1. **Self-RAG 决策**（`src/rag/self_rag.py:249`）：`RETRIEVE / SQL / CALCULATE / DIRECT`，关键词启发式优先，未命中再交给 LLM 决策。
   - 近期修正：`calc_markers` **只保留强意图词**（计算/测算/扬程/雷诺/优化方案/泵组优化/能耗分析/敏感性），移除“摩阻/水力/压降”等领域名词——它们在故障诊断与规范问答中常见，命中会错误短路到 `CALCULATE`，导致知识问答零命中（`src/rag/self_rag.py:175`）。
2. **查询改写与 hooks**：`QueryRewriter`（`src/rag/self_rag.py:361`）支持 rewrite / expand / decompose / HyDE；`src/rag/hooks.py` 把 multi-query、decompose、HyDE、question-refine、graph-traversal-LLM 作为可插拔前置步骤，开关关闭时逐字节 no-op，hook 异常自动降级。
3. **多路 Agentic 检索**（`plan_routes`，`src/rag/self_rag.py:329`）：默认先 `hybrid`，检测到因果/关系/规范信号追加 `graph`，检测到项目/字段/列表信号追加 `database`；每步之后用 `_evaluate_agentic_quality` 判断是否可以提前结束，并写入 `agentic_trace`。
4. **混合检索 + 重排**：`HybridRetriever`（`src/rag/hybrid_retriever.py:31`）稠密 0.7 / 稀疏 0.3，RRF 融合，再过 `gte-rerank`，阈值 0.5。
5. **CRAG 质量评估**：LLM 判 high/medium/low，低质量会标记 `should_fallback`；评估失败按平均分降级判定。
6. **ENRICH 反馈**：`src/rag/relevance_feedback.py` 基于历史相关性反馈做 Rocchio 重排，受 `RAG_USE_RELEVANCE_FEEDBACK` + `feedback` 参数双门控。

### 3.3 Graph RAG：纯向量驱动（近期改造重点）

`src/rag/graph_rag.py:27` 的 `GraphRAGRetriever.retrieve()` 是图谱检索的统一入口。当前实现**完全由向量驱动，无文本名字匹配回退**：

| 腿 | 实现 | 产出 |
|----|------|------|
| 边向量腿 | `edge_search`（`src/rag/edge_vector_store.py:273`） | 边描述向量相似命中 → `graph_edge` 上下文 + 命中边端点作为种子 |
| 社区向量腿 | `community_search`（`src/knowledge_graph/community.py:412`） | 社区摘要向量相似命中 → `graph_community` 上下文，带 `source_docs/chunk_ids` |
| 邻域填充 | `kg.get_subgraph_for_visualization(seed, depth=1)` | 种子节点 1-hop 子图，仅作辅助 |

关键设计：

- **双腿轮替入列**（`src/rag/graph_rag.py:52`）：`edge1, comm1, edge2, comm2, ...`。此前先挂边腿再做 1-hop 展开会吃光 `top_k` 预算，社区腿被尾部截断导致“社区向量腿零贡献”（线上 `top_k=3` 时 100% 丢失）；轮替后 `top_k>=2` 两腿都能进结果。
- **1-hop 邻域降级为辅助填充**：只在两腿之后、预算有剩余时展开，最多 `_MAX_EXPANDED_SEEDS=3` 个种子（`src/rag/graph_rag.py:89`）。
- **无命中返回 `[]`**：向量腿全空（开关关闭 / 无向量 / embedding 失败）时不做文本匹配回退，返回空上下文交给上层降级。
- 彻底移除了 LLM 实体抽取、`match_nodes_by_text` 名字匹配与从实体出发的 depth-2 BFS；`graph_agent` 的 general 与结构化查询（`fault_cause / standards / equipment_chain`）也统一改为向量种子驱动（`src/agents/graph_agent.py:150`、`src/agents/graph_agent.py:214`）。

### 3.4 知识图谱与社区层

- `KnowledgeGraphBuilder`（`src/knowledge_graph/builder.py`）：从文档与 registry 构建 networkx 有向图；结构化查询拆出 `fault_causes_from_nodes / equipment_chain_from_nodes / standards_from_nodes`，候选做 ≤2 跳有界回溯归一化到目标类型。
- **六维关系蒸馏**（`src/tools/distill_long_document.py`、`src/rag/knowledge_ingest.py`）：故障因果链 / 跨故障共享 / 设备链路 / 标准引用 / 步骤顺序 / 知识点 → 图谱 → PageRank（`src/knowledge_graph/graph_rank.py`）+ 边向量 + 社区，全链自动刷新，未注册文档自动入库。
  - 近期修正：`standards.references` 的目标语义限定为**参数 / 条款 / 机制对象**，并加守卫拦截 `std → fault` 脏边；已清理 4 条历史脏边并全刷缓存。
- **社区发现**（`src/knowledge_graph/community.py:75`）：弱连通分量切分，>50 节点时按 NodeType 大类（fault / equipment / standard / document）细分；规则摘要（可解释、无 LLM）→ 384 维向量 → `knowledge_base/.registry/communities.json` + Milvus 社区集合。当前规模约 **2379 节点 / 416 条边 / 23 个社区**。
- **对话入口自动路由**（`RAG_AUTO_ROUTE`，`src/agents/knowledge_agent.py:235`）：LLM 判断 `fault_cause / equipment_chain / retrieve`，路由到 GraphAgent 或默认 RAG；失败一律回退默认检索，不改变既有行为。

---

## 4. 近期关键修改（相对 origin/main）

1. `648cffc` 图谱检索全链路断名字匹配 + BFS：三个检索面改纯向量驱动，无关词不再文本回退。
2. `1a72654` Graph RAG 社区腿零贡献修复：`retrieve()` 双腿轮替入列，1-hop 邻域降级为辅助填充。
3. `0d28148` Self-RAG 摩阻 `CALCULATE` 短路清理；`distill` 的 standards 目标语义改为参数并清脏边、全刷缓存；修正 `RAG_USE_HYDE` 死键（正确开关是 `RAG_HYDE`）。
4. `d88d94d` 六维回填后重建社区索引 `communities.json`。
5. `f4f9e2e` / `d5aa868` 智能体工作流与智能报告体验、前端知识库中枢与图谱看板。

设计取向：**检索面统一向量化、可插拔开关默认兼容、任何增强失败都 no-op 降级**，避免规则/文本匹配与向量检索互相污染。

### 4.1 后续补齐的能力（本地 Gemma 4 驱动）

在以上基线之上，又补齐了原先"代码在但没启用/没接上"的几项：

- **LLM 后端**：切到本地 oMLX 上的 `gemma-4-26B-A4B-it-QAT-MLX-4bit`（OpenAI 兼容端点 `http://127.0.0.1:8199/v1`），对话、工具调用、Self-RAG 决策、最终合成、社区摘要统一由它驱动，无需外部 API key。
- **高级 RAG hooks 已启用**：`RAG_MULTI_QUERY` / `RAG_DECOMPOSE` / `RAG_HYDE`、`RAG_AUTO_ROUTE`、`RAG_USE_RELEVANCE_FEEDBACK` 全部打开；修复了 `register_ingest_llm_extract_hook()` 从未被调用导致 `RAG_LLM_EXTRACT` / `RAG_DISTILL_EXPERT_GRAPH` 成为死开关的问题。
- **记忆接入主图**：`src/memory` 的会话记忆 + Redis 长期记忆 + LLM 摘要真正接入 ReAct 主图（`src/workflows/graph.py` 的 `_memory_system_message` / `_persist_memory`）；达到 `AGENT_MEMORY_SUMMARY_THRESHOLD` 时自动摘要写回。
- **鉴权修复**：`src/api/middleware/auth.py` 的假校验改为白名单（恒定时间比较）+ Sa-Token Redis 会话校验 + HMAC 签名 token（`create_agent_token`），任意非空 token 不再放行。
- **社区摘要可走 LLM**：`RAG_GRAPH_COMMUNITY_LLM_SUMMARY` 打开时用 Gemma 4 把规则摘要改写成自然语言，失败自动降级规则摘要；专家种子节点补 `doc_id`，社区 `source_docs` 不再全空。
- **评测闭环**：`scripts/eval_ragas_metrics.py` 的生成侧从降级标注改为 Gemma 4 LLM judge，输出真实 `faithfulness` / `answer_relevancy`，五指标闭环不再依赖外部 ragas key。

> `RAG_GRAPH_TRAVERSAL_LLM` 保持关闭：图谱检索已统一为纯向量驱动（边向量+社区向量），该 hook 无注册实现且与向量腿冲突。

---

## 5. 快速开始

### 后端微服务

```bash
cd pipeline-energy-cloud
docker-compose up -d          # MySQL / Redis / Nacos / MinIO / Milvus
mvn clean package -DskipTests
java -jar pipeline-gateway/target/pipeline-gateway-1.0.0-SNAPSHOT.jar
java -jar pipeline-auth/target/pipeline-auth-1.0.0-SNAPSHOT.jar
java -jar pipeline-data/target/pipeline-data-1.0.0-SNAPSHOT.jar
java -jar pipeline-calculation/target/pipeline-calculation-1.0.0-SNAPSHOT.jar
```

### 智能体服务

```bash
cd pipeline-agent
cp .env.example .env          # 填入 LLM / DB / Milvus / Java 网关配置
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 本地 Gemma 4（oMLX）：先确认服务已启动且模型已加载
lms ls                         # 或 /Users/Admin/.omlx/bin/omlx start
python main.py                # 或 uvicorn src.api.main:app --host 0.0.0.0 --port 8100
```

当前 `.env` 已配置：`OPENAI_API_BASE=http://127.0.0.1:8199/v1`、`LLM_MODEL=gemma-4-26B-A4B-it-QAT-MLX-4bit`，router/synthesis/graph 各模型均指向同一本地模型。

启动时会自动初始化 MCP Hub、Agent 工作流、知识库索引与知识图谱（失败均为非致命告警）。

### 前端

```bash
cd pipeline-react
npm install
npm run dev                   # http://localhost:5173
```

默认账号：`admin / admin123`。

---

## 6. 关键配置速查（`pipeline-agent/.env`）

| 变量 | 当前值 | 说明 |
|------|--------|------|
| `OPENAI_API_BASE` / `LLM_MODEL` | oMLX / Gemma 4 | 本地 LLM 端点与模型 |
| `TOOL_SEARCH_ENABLED` | true | 动态工具选择；关闭则全量工具注入 |
| `AGENT_USE_MEMORY` / `AGENT_MEMORY_SUMMARY_THRESHOLD` | true / 10 | 主图记忆接入与摘要阈值 |
| `RAG_USE_SELF_RAG` / `RAG_USE_CRAG` | true | Self-RAG 决策 / CRAG 质量评估 |
| `RAG_MULTI_QUERY` / `RAG_DECOMPOSE` / `RAG_HYDE` / `RAG_QUESTION_REFINE` | true | 检索前可插拔 hooks（已启用） |
| `RAG_AUTO_ROUTE` / `RAG_USE_RELEVANCE_FEEDBACK` | true | LLM 自动路由 / ENRICH 反馈重排 |
| `RAG_LLM_EXTRACT` / `RAG_DISTILL_EXPERT_GRAPH` | true | 入库前 LLM 抽取 / 专家图蒸馏 |
| `RAG_GRAPH_COMMUNITY` / `RAG_GRAPH_EDGE_VECTORS` | true | Graph RAG 社区 / 边向量腿 |
| `RAG_GRAPH_COMMUNITY_LLM_SUMMARY` | true | 社区摘要走 LLM（失败降级规则） |
| `EMBEDDING_BACKEND` | local | `local`(384维 MiniLM) / `api` |
| `ALLOWED_BEARER_TOKENS` | 白名单 | 显式放行的 token（另支持 Sa-Token/HMAC） |
| `CHECKPOINT_BACKEND` | memory | 会话检查点，可切 redis |
| `SKIP_STARTUP_WARMUP` | false | 跳过启动索引预热 |

> 注意：`RAG_USE_HYDE` 是历史死键，从未生效；启用 HyDE 请设置 `RAG_HYDE=true`。

---

## 7. 验证入口

- 健康检查：`GET http://localhost:8100/api/v1/health`
- API 文档：DEBUG 模式下 `http://localhost:8100/docs`
- 图谱查询：`POST /api/v1/graph/query`
- 对话：`POST /api/v1/chat`、`POST /api/v2/chat`（流式）
- 回归测试：`cd pipeline-agent && pytest tests/`
- 离线报告：`pipeline-agent/社区层与本地向量实现报告.md`、`pipeline-agent/ENRICH反馈闭环与评测方法论报告.md`、`pipeline-agent/RAGAS评测分析报告.md`

更多设计资料见根目录 `智能体系统设计方案.md`、`项目架构文档.md`、`方案.md`。
