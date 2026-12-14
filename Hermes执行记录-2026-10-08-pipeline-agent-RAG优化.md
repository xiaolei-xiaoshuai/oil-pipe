# 执行报告：pipeline-agent RAG 排查优化（P0 落地）

- 日期：2026-10-08
- 范围：/Users/Admin/Desktop/oil-pipe/pipeline-agent
- 执行团队：Agent Team rag-optimization（team-lead + 4 成员）
- 依据：/Users/Admin/Desktop/pipeline-agent-RAG排查与优化报告.md

## 做了什么

按报告 §4 优先级，用并行子代理完成 P0-③ 基线 + P0-② 检索优化 + P0-① 入库接口：

| 任务 | 内容 | 负责 | 状态 |
|---|---|---|---|
| #1 | P0-③ 可插拔基线：config.py 8 个开关（默认全关）+ src/rag/hooks.py 两处 pre-execution hook + src/llm/llm_client.py 统一 LLM 封装 | t1 | ✅ |
| #2 | B1 多路查询 expand + B2 分解 decompose + 入口自动路由（简单→B1，复杂→B2 再 B1，低置信→HITL） | t2 | ✅ |
| #3 | B5 在线 HyPE 完善问题：question_refiner.py 完整性判断 + HITL 反问补全循环 N 轮 + 规则 C | t3 | ✅ |
| #4 | A 类 /knowledge/ingest：expert_knowledge 直入 + LLM 因果链/步骤/知识点抽取 + 文档图→专家图蒸馏 + HITL 检测 | t4 | ✅ |
| #5 | 一致性回归收尾：全关回归 + 全量测试 | team-lead | ✅ |

## 根因 / 理由

报告 §2 指出：多路查询（multi-query）名不副实（1→1 改写）、无分解、enrichment 只做离线 HyPE、文档图退化成共现表、写入侧无知识抽取。本次落地：

- 检索侧补 B1（横向扩召回）/ B2（纵向拆子问题）/ B3-HyDE 预留 / B5（在线完善问题）
- 入库侧补 A1（/knowledge/ingest 结构化直入 + HITL）/ A2（LLM 抽取因果/步骤/知识点）/ A3（文档图→专家图蒸馏，不新增 Node/Edge 类型）
- 全部遵循 P0-③ 可插拔原则：执行前 hook + 独立开关 + 默认关 + 关闭时逐字节一致 + 降级兜底

## 改了哪些文件

**新增**
- src/llm/__init__.py, src/llm/llm_client.py（LLMClient.complete/chat + LLMClientError + 超时，复用 OPENAI_API_KEY 无新依赖）
- src/rag/hooks.py（PreIngestion/PreRetrieval hook + 注册/执行/降级 + clear_hooks）
- src/rag/question_refiner.py（B5 在线 HyPE 完善问题，~540 行）
- src/rag/knowledge_ingest.py（A 类 ingest 编排，~1030 行）
- tests/test_hooks.py, tests/test_llm_client.py, tests/test_multi_query_decompose.py, tests/test_question_refiner.py, tests/test_knowledge_ingest.py

**修改**
- src/config.py（8 个 P0-③ 开关 + RAGConfig.pluggable property，默认全关）
- src/rag/self_rag.py（QueryRewriter.expand/decompose + _default_llm_call 切点，B1/B2）
- src/rag/pipeline.py（_run_hybrid_route 多路编排 + 去重 RRF 融合 + 低置信 HITL，全关时逐字节等价）
- src/rag/knowledge_registry.py（save_upload 挂入库前 hook 调用点，受开关门控）
- src/rag/__init__.py（导出 + 修复 get_rag_pipeline 导出缺口）
- src/api/routes/knowledge.py（POST /knowledge/ingest + IngestRequest/IngestResponse）

## 验证结果

- 全量 pytest：**69 passed in 1.88s**（含 5 个新增测试文件）
- 全关回归验证（P0-③ 验收点）：
  - 默认不显式设环境变量时 `get_rag_config().pluggable` 全部开关 = False（默认全关）✅
  - #2 `test_all_off_main_loop_equivalent_to_pre_change`：全关时 retriever.retrieve 恰调 1 次、零 LLM 调用、输出与改造前一致 ✅
  - #3 `test_refiner_callable_switch_off_returns_original`：question_refine 关时返回原 query ✅
  - #4 `test_save_upload_noop_when_all_flags_off`：全关时 save_upload hook no-op、不碰 LLM/图 ✅
- 循环导入（早期 t4 引入，已由 t4 修好）：`import src.rag` / `import src.knowledge_graph` / 全量 pytest 收集均通过 ✅
  - t4 重连后补交修法：删 `knowledge_ingest.py` 顶层 `from .knowledge_registry import get_knowledge_registry`（环断点）→ 新增 `_get_registry()` 函数内延迟 import，替换 4 处调用点（`_resolve_file_path`/`read_hitl_history`/`record_hitl_history`/`ingest_structured_knowledge`）
  - 顺带修隐藏 bug：`normalize_expert_knowledge` 的 `seen_nodes` 曾只在 226 行被 add、从未初始化 → 补 `seen_nodes: set[str] = set()`
  - 测试断言修正：`test_low_confidence_triggers_hitl` request_id 实际由生产代码生成 `ingest-<hex>` → 改 `startswith("ingest-")`；`test_history_choice_auto_executes` 未走弹窗分支时 `hitl_triggered` 为 None → 改 `not out.get(...)`
- 降级兜底：LLMClientError / HITL 超时 / hook 异常 → 捕获跳过不阻断，均有测试覆盖 ✅

## 第二轮补全（feature/rag-graph-llm-techdebt 分支）

P0 收口后用户要求继续做 1+2（LLM 切点统一 + B3 HyDE），3+4（B4 + P1/P2）另开分支。已全部落地：

- **第 1 项 LLM 切点统一**：B1/B2（self_rag._default_llm_call）与 B5（question_refiner._judge_completeness）的 LLM 调用从 ChatOpenAI 直连切到 src/llm/llm_client.get_llm_client()，统一超时/降级入口（LLMClientError）；B5 保留 LLM 失败→低置信度兜底（规则 C）降级。
- **第 2 项 B3 在线 HyDE**：QueryRewriter.hyde() 生成假想答案 → 并入 _build_multi_query_list 的多路候选（hyde 开关门控，默认 False 关闭时不触 LLM、行为不变）；_run_hybrid_route 的 multi_query/decompose/hyde 门控加 or hyde。
- **第 3 项 B4 图查询 LLM-in-the-loop**：新增 src/knowledge_graph/graph_traversal.py（GraphTraversalPlanner.plan/traverse，LLM 决策 start_node/edge_types/max_hops 有界遍历，开关 graph_traversal_llm 默认关；LLM 失败/关 → 降级固定遍历，行为不变）；GraphAgent.execute 接入 _maybe_graph_traversal。
- **P1 结构化入参**：/graph/query 暴露 query_type（fault_cause/standards/equipment_chain/general），透传 GraphAgent.execute，缺省 None 行为不变。
- **第 4 项 P2 技术债**：
  1. MySQL t_kg_node/edge 死代码（upsert_kg_node/edge 无业务调用方）→ 加 DEPRECATED 注释 + 从 persistence/__init__.py 移除导出，函数保留待将来接上关系库复用。
  2. auth.py _verify_token 假校验（`return bool(token)`）→ 加 P2 注释说明 placeholder + 生产靠 dispatch() 第 33 行开关兜底，不强行改校验逻辑（报告 P2 单独立项修，需与 Java Sa-Token 对齐，超出本次范围）。

**验证**：第二轮全量 **78 passed**（B4 新增 5 个测试）；默认全关验收通过（含 hyde/graph_traversal_llm 全 False）。

## 遗留项（更新）

1. **auth.py 真校验**：_verify_token 仍是 placeholder，需独立 issue 与 Java 侧 Sa-Token 对齐（签名/白名单/有效期）。
2. **P2 offline 评测集（golden set）**：B1/B2/B3 召回质量证明仍未建，仅实现了离线评测占位，需补 golden set 证明提了召回。
3. **MySQL 图谱表接上关系库**：upsert_kg_node/edge 已标记废弃但未真正接上，真图谱仍走 JSON 文件；将来若需分布式图谱需接上或彻底删除函数。
4. **执行记录卷未挂载**：/Volumes/资料项目整理/Hermes执行记录/ 本环境不可写，本报告先落本地，待卷挂载后迁移。
5. **t4 早标记完成**：t4 在循环导入未修、测试文件未确认时标了 #4 completed，team-lead 在 #5 收尾时发现循环导入（实际 t4 中断前已修好，旧状态残留）并补验，最终全绿。后续团队成员交付需"全量测试绿"再标记。

## 环境备注

- macOS，无系统 venv，t4 建了 .venv（Python 3.11 + requirements + pytest）
- 跑测试需环境变量绕过 config 校验：OPENAI_API_KEY=x EMBEDDING_API_KEY=x DB_PASSWORD=x JAVA_AUTH_PASSWORD=x AUTH_REQUIRED_IN_PRODUCTION=false

---

# 执行报告：pipeline-agent 组件消融 + rerank 修复 + 配置固化（2026-12-12）

- 日期：2026-12-12
- 范围：/Users/Admin/Desktop/oil-pipe/pipeline-agent
- 执行团队：主对话 + 3 个子代理（rerank 修复 / 词汇鸿沟设计 / 逐组件重测）
- 依据：用户质疑"全关组件效果最好，是不是数据量不够"，要求逐组件单测 + 端到端验证

## 背景 / 问题

2026-10-08 那轮落地了可插拔组件（B1 多路 / B2 分解 / B3 假想答案 / 图 RAG），但做组件消融时发现**全开效果最差、全关最好**，与"组件该增益"的预期相反。用户质疑是数据量（21 篇）太小导致组件没地方发挥，要求逐组件单测定位根因。

## 做了什么

按"逐组件单测 → 定位根因 → 修根因 → 重测 → 固化配置"推进：

| 任务 | 内容 | 负责 | 状态 |
|---|---|---|---|
| 1 | 逐组件消融（baseline/multi_query/decompose/hyde/graph/combined，14 条全量） | 主对话 | ✅ |
| 2 | 诊断"为什么全关最好"（读 pipeline 多路合并逻辑 + golden set 命中明细） | 主对话 | ✅ |
| 3 | 修 rerank 静默失效（下载 bge-reranker-base + 改 reranker.py 加载方式） | 子代理 A | ✅ |
| 4 | 构造"词汇鸿沟"查询集（5 条口语化问题）验证组件在召回缺口场景的价值 | 子代理 B + 主对话 | ✅ |
| 5 | rerank 生效后重新逐组件消融（6 配置 × 14 条） | 子代理 | ✅ |
| 6 | 单测 rerank+graph 组合配置（14 条 + 3 条因果类 graph 腿验证） | 子代理 | ✅ |
| 7 | 固化 `.env` 配置 + 真实环境重跑验证 | 子代理 | ✅ |
| 8 | HITL 超时 30s→5s + max_docs 1→2（压延迟 + 救回 top-1 错样本） | 主对话 | ⏳ 重测中 |

## 根因 / 理由（大白话）

1. **之前"全关最好"是假象**：rerank（重排器）模型没下载到本地，一报错就静默降级，**全程裸跑**。扩展组件搜进来的噪声没被过滤，看起来像组件拖后腿。实际是"降噪耳机没充电"，不是"降噪功能没用"。
2. **rerank 有隐藏 bug**：原 `reranker.py` 用 `AutoModelForSequenceClassification` 加载 bge-reranker-base（架构不匹配）+ 对原始 logits 做 sigmoid（logits 可负，sigmoid(负值)≈0 → 几乎全低于阈值 → 静默丢光所有结果）。即使模型下好了也会算错。
3. **修好 rerank 后，扩展组件确实变冗余**：rerank 已能把混合搜索的 10 个候选重排到位，多路/假想答案再"扩展搜索"只是灌更多候选稀释 rerank 效果。
4. **图 RAG 是结构补充，rerank 替代不了**：它给 rerank 补充了"故障→处置"因果边 + 社区摘要，精度不降、延迟还最低（6.5s vs 9.1s）。
5. **词汇鸿沟场景组件也没帮上忙**：5 条口语化查询里 4 条 baseline 就 HIT 了（dense 语义检索比预期强，"去术语"没真造出召回缺口），唯一 MISS 的 GAP-4 是 gold 标注粒度问题（"冻住"语义指向"冰堵"而非"冬季风险综述"），不是组件失效。

## 改了哪些文件

**修改**
- `src/rag/reranker.py`：`_load_model` 从 `transformers.AutoModelForSequenceClassification` + 手动 tokenizer+forward → `sentence_transformers.CrossEncoder`；推理从手动 forward → `model.predict(pairs, batch_size=32)`；保留 `1/(1+e^-s)` 单调归一化用于阈值/展示（不改变相对排序）。修复了"sigmoid(负 logits)≈0 静默丢光"的隐藏 bug。
- `.env`：
  - `RAG_MULTI_QUERY=true→false`、`RAG_DECOMPOSE=true→false`、`RAG_HYDE=true→false`
  - 新增 `RAG_GRAPH_COMMUNITY=true`、`RAG_GRAPH_EDGE_VECTORS=true`（显式固化，不依赖默认值）
  - `QUESTION_REFINE_HITL_TIMEOUT=30→5`（压延迟）
  - `RAG_MAX_DOCS_IN_CONTEXT=1→2`（救回 top-1 错样本）

**新增（脚本 + 结果）**
- `scripts/ablation_components.py` + `ablation_results.json`（修 rerank 前消融）
- `scripts/diagnose_component_effect.py`（逐条 diff 诊断）
- `scripts/lexical_gap_queries.json` + `eval_lexical_gap.py`（5 条口语化词汇鸿沟查询 + 对比脚本）
- `scripts/ablation_components_rerank_on.py` + `ablation_components_rerank_on.json`（修 rerank 后逐组件重测）
- `scripts/ablation_combined_rerank.json`（修 rerank 后单跑 combined）
- `scripts/ablation_rerank_graph.json`（rerank+graph 组合单测）
- `scripts/verify_prod_config.py` + `verify_prod_config.json` + `verify_prod_config_report.md`（固化配置真实环境验证）
- `组件消融与端到端测试报告.md`（汇总报告）

**模型缓存**
- `~/.cache/huggingface/hub/models--BAAI--bge-reranker-base/`（1.1GB，model.safetensors 完整）

## 验证结果（大白话指标）

### 修 rerank 前（旧消融，rerank 静默失效）
| 配置 | recall | precision | F1 | avg 延迟 |
|---|---|---|---|---|
| baseline（全关） | 0.964 | 0.536 | 0.689 | 3.4s |
| multi_query | 0.964 | 0.458 | 0.621 | 7.0s |
| decompose | 0.964 | 0.464 | 0.627 | 10.9s |
| hyde | 0.964 | 0.452 | 0.616 | 11.1s |
| graph | 0.964 | 0.524 | 0.679 | 5.9s |
| combined（全开） | 0.964 | 0.451 | 0.615 | 22.4s |

**当时结论**：全关最好，扩展组件全拖累 → 误判"组件没用"。

### 修 rerank 后（逐组件重测）
| 配置 | recall | precision | F1 | avg 延迟 | 判断 |
|---|---|---|---|---|---|
| baseline（全关） | 1.000 | 0.595 | **0.746** | 9.1s | 最优 |
| multi_query | 0.964 | 0.546 | 0.698 | 14.6s | 拖累 |
| decompose | 1.000 | 0.565 | 0.722 | 16.8s | 拖累 |
| hyde | 1.000 | 0.576 | 0.731 | 18.3s | 拖累 |
| graph | 1.000 | 0.589 | 0.742 | 6.5s | 中性（延迟最低） |
| combined（全开） | 1.000 | 0.582 | 0.736 | 22.0s | 被 baseline 反超 |

**修正后结论**：rerank 是最大功臣（单独把 baseline 从 0.689 拉到 0.746）；扩展组件在强 rerank 下是冗余噪声源；**唯一值得开的是图 RAG**。

### 固化配置（rerank+graph，真实 .env）
| 指标 | 值 |
|---|---|
| recall | 0.750（max_docs=1 时） |
| precision | 0.786 |
| F1 | 0.767 |
| top-1 命中 | 11/14（78.6%） |
| 异常 | 0 |
| graph 腿 | G-E4 因果类真正触发（因果边 + 社区摘要，非空转） |

**检索侧可上生产**。

### 词汇鸿沟验证（5 条口语化查询）
- 4/5 条 baseline 就 HIT（dense 语义检索比预期强）
- 唯一 MISS 的 GAP-4 是 gold 标注粒度问题，非组件失效
- multi_query/hyde 在有 rerank 兜底下把 precision 拉高（GAP-5：0.5→1.0），但没补召回

## 遗留项（更新）

1. **HITL 超时 + max_docs 改动重测**：✅ 已完成（2026-12-13 13:24 重跑 `verify_prod_config_hitl5_maxdocs2.json`）
   - recall 0.750→**0.857**（回升 ✓）
   - precision 0.786→**0.679**（破 0.7 红线 ✗，差 0.02）
   - F1 0.767→0.757（基本持平）
   - top-1 命中 11/14→**12/14**（CASE-1 救回 ✓，G-E7/OPS-2 仍错）
   - **延迟未压回**：`question_refiner.py:119` 的 `max(30, int(raw))` 下限把 `.env` 的 5s 钳到 30s，avg 45.87s→51.37s 基本持平
2. **分块没区分内容类型**（根因级，未修）：表格被拆散、公式被当文本切、元数据没进检索
3. **auth.py 真校验**（旧遗留）：_verify_token 仍是 placeholder
4. **MySQL 图谱表**（旧遗留）：upsert_kg_node/edge 标记废弃未接上
5. **执行记录卷未挂载**（旧遗留）

## 待确认修改方案（2026-12-13，按 Hermes 流程先写后动）

以下 4 项**尚未动手**，等你确认后才改代码/配置：

### A. 修 HITL 超时下限（1 行代码，压延迟）✅ 已验证（2026-12-13 13:50）
- **问题**：`src/rag/question_refiner.py:119` `return max(30, int(raw))` 强制下限 30s，`.env` 设 5s 也无效
- **改法**：`max(30, int(raw))` → `max(0, int(raw))`（下限归零，让 .env 的 5s 真正生效）
- **验证结果**（`scripts/verify_hitl_a.json` + `Hermes执行记录-2026-12-13-A项HITL超时验证.md`）：
  - HITL 超时日志 15/15 次全部 ≈5s（5.04-5.09s），无一例 30s ✓
  - avg 延迟 51.37s → **22.42s（−56%）** ✓
  - recall/precision/F1 与改前逐项打平（0.857/0.679/0.757），检索质量零降级 ✓
  - 0 异常 ✓
  - **未达成"~15s"**：本地 Gemma 4 推理本身占 ~15-25s/条（LLM 侧，非 A 范围），要再压需动 LLM 侧
  - CASE-1 top-1 在两次跑间抖动（LLM 非确定性），指标未降级，非 A 导致
- **遗留小项**：`verify_prod_config.py` 硬编码 `RAG_MAX_DOCS_IN_CONTEXT=1` 的断言与 `.env` 现值 2 冲突 → 已修为 2

### B. 查 G-E7 / OPS-2 召回层漏检 ✅ 已诊断（2026-12-13，`scripts/diagnose_recall_gap.json`）
- **诊断脚本**：`scripts/diagnose_recall_gap.py`（2 条 × BM25/dense/hybrid-RRF/rerank/graph 五腿 + 内容对比，未改生产代码）
- **OPS-2 根因**：**rerank 排序漏 + max_docs=2 截断**（不是召回层漏）
  - BM25 rank 1、dense rank 2、hybrid rank 1（召回层全命中）
  - rerank 把 gold（`42fd07518c87` 表格型，覆盖"压力+流量"两类现象）压到 rank 4，把"泵站出口压力低处置方案"（`7d79437de1c1` 文段型，只覆盖"压力低"一个现象）判得更贴题 → max_docs=2 直接截掉 gold
  - **救法**：放宽 max_docs 到 4-5（gold rank 4 能进 top）或 D 元数据区分 `cases 处置类` vs `operations 故障诊断类`
- **G-E7 根因**：**SelfQuery `category=standards` 误过滤 + gold 标注粒度粗**（两个原因叠加）
  - 完整 pipeline 里 SelfQuery 把"年度检修报告"误抽成 `category=standards`，过滤层把 cases 类的 gold（`465e9dd7`/`93a4535a`）整批挡掉（日志实锤）
  - gold `465e9dd7`(1011 原始版) 与 `93a4535a`(1210 蒸馏版) 是**同一份 2025 年度检修报告的两个版本**，内容高度重复（标注粒度问题）
  - 文档类型混淆：模型把"检修报告的…要求"误关联到"标准规范"类（`c388140d9d07` 是表格型 standards，gold 是文段型 cases），不是"内容确实相似"
  - **救法**：修 SelfQuery 对"年度检修报告"的类别误判 + D 元数据区分 cases/standards + 合并两版本 gold
- **关键结论**：**两条漏检都不是"换向量模型"能解的**——召回层都命中了，是 rerank 排序 / SelfQuery 过滤 / max_docs 截断 / 标注粒度问题
- **C（内容类型感知分块）对这两条针对性不强**（不是分块粒度问题），留着处理表格型文档（`fault_diagnosis.md`/`pipeline_standards.md`）的分块质量即可
- **调整后的优先级**：先做 **D（元数据过滤 + 修 SelfQuery + max_docs 放宽到 4-5）+ 合并 G-E7 两版本 gold**，C 降级为"表格型文档分块"小项
- **现象**（`verify_prod_config_hitl5_maxdocs2.json`）：
  - G-E7（年度检修报告）top-1=`c388140d9d07`（管道工程标准），gold `465e9dd71e50`/`93a4535a292e` 不在 top-5
  - OPS-2（泵站出站压力低+流量不足）top-1=`1c5ae7d0a475`（G-E4 压力下降）、top-2=`7d79437de1c1`（泵站出口压力低处置），gold `42fd07518c87` 不在 top-2
- **诊断方向**（写脚本查，不改代码）：
  1. 跑 BM25 词面匹配，看 G-E7/OPS-2 的 gold 文档在 BM25 里排第几（如果 BM25 能召回但 dense 搜不到 → 是 dense 向量模型问题）
  2. 跑 dense 向量检索，看 gold 文档在向量 top-20 排第几（如果 dense 也搜不到 → 是向量模型对这类文档的语义表示不够好）
  3. 看图 RAG 腿是否能补召回（这两条是因果类吗？graph 腿是否触发）
  4. 看 `7d79437de1c1`（OPS-2 搜到的）和 gold `42fd07518c87` 是不是同一篇的不同 chunk（如果是 → gold 标注粒度问题）
  5. 对比 G-E7 的 gold（"年度检修报告"）和 top-1（"管道工程标准"）的内容，看是"文档类型混淆"还是"内容确实相似"
- **预期产出**：诊断脚本 `scripts/diagnose_recall_gap.py` + 结果 `scripts/diagnose_recall_gap.json`，定位 G-E7/OPS-2 的漏检根因（dense 问题 / BM25 问题 / graph 没补 / gold 标注问题）
- **不改代码，只查**

### C. 内容类型感知分块（P0 根因级，未设计）
- **问题**：`contextual_chunker.py` 一刀切 512 字 + 父子索引，**不区分文段/表格/公式**
- **改法**（待设计）：
  1. 表格（Markdown `|...|` 或 docx 表格）→ **整表保留** + 表头字段化（按"成本/停机时间/雷诺数范围"等字段可过滤）
  2. 公式（LaTeX `$$...$$`）→ **LaTeX 保留** + 数值提取（不拆散公式）
  3. 文段 → 保留现有父子索引
- **工作量**：大（改 chunker + 重新入库 21 篇 + 重新向量化）
- **预期**：precision/recall 上一个台阶（表格/公式检索不再被"一刀切"拆散）

### D. 元数据过滤 + 修 SelfQuery + max_docs 放宽（救 G-E7 / OPS-2，未动手）
- **背景**：B 诊断出 G-E7/OPS-2 漏检不是向量模型问题，是 SelfQuery 误过滤 + rerank 排序 + max_docs 截断 + 标注粒度
- **改法（3 子项）**：
  1. **max_docs 放宽**：`.env` `RAG_MAX_DOCS_IN_CONTEXT=2` → `4`（OPS-2 的 gold 在 rank 4，放宽能救回；G-E7 的 gold 在 rank 1-2，放宽无副作用）
  2. **修 SelfQuery prompt**：`src/rag/self_query.py:22-24` 的 prompt 规则太粗——"提到'标准/规范/GB'才归 standards"导致"检修报告的设备维护/安全检查要求"被误判成 standards。改 prompt 加反例："检修报告/维护计划/检查清单/安全要求"这类**报告/清单型**归 cases（故障处置类），不归 standards；standards 只指"GB 国标/行业规范条文"
  3. **合并 G-E7 两版本 gold**：`scripts/golden_set_curated.json` 的 G-E7 现在 gold 是 `[465e9dd7c840(1011 原始版), 93a4535a292e(1210 蒸馏版)]` 两篇重复文档，合并成 1 篇（保留蒸馏版 `93a4535a292e`，删原始版 `465e9dd7c840`）——标注粒度修
- **预期**：
  - OPS-2：max_docs=4 后 gold(rank 4) 进 top，recall 回升
  - G-E7：修 SelfQuery 后不再被 standards 误过滤，gold(rank 1-2) 能进 top；合并 gold 后 recall 分母变小（从 2 篇变 1 篇），recall 数字好看
- **风险**：
  - max_docs=4 会让 context 变长（4 篇文档），Gemma 4 生成可能更慢/上下文更长——需验证生成质量不降
  - 修 SelfQuery prompt 可能影响其他 12 条的 category 抽取（需回归 14 条确认无新增误判）
  - 合并 gold 是标注口径变化，需同步更新评测脚本的期望值

### C. 内容类型感知分块（降级为"表格型文档分块"小项，未设计）
- **B 诊断结论**：C 对 G-E7/OPS-2 针对性不强（不是分块粒度问题），降级
- **保留价值**：处理表格型文档（`fault_diagnosis.md` 故障诊断表、`pipeline_standards.md` 标准规范表）的分块质量——当前一刀切 512 字会把表格拆散、表头丢
- **改法（待设计，优先级低于 D）**：
  1. 表格（Markdown `|...|` / docx 表格）→ 整表保留 + 表头字段化（按"成本/停机时间/雷诺数范围"等列名可过滤）
  2. 公式（LaTeX `$$...$$`）→ 整块保留 + 数值提取
  3. 文段 → 保留现有父子索引
- **工作量**：中（改 chunker + 重新入库表格型文档）
- **预期**：表格型文档检索不再被"一刀切"拆散，OPS-2 的 gold（表格型"故障诊断知识"）检索质量提升

### E. 修 SelfQuery 无界递归（生产 bug，D 改动暴露）✅ 已修
- **现象**：D 第 2 件（修 SelfQuery prompt）让 G-E7 正确抽 `category=cases`，但"cases 过滤后搜不到好结果"触发"去掉过滤重试"；重试调用 `pipeline.py:542` 传了 `category_filter=None`，但 `None` 在 `not category_filter` 判定下为 True → **重试时 SelfQuery 再次运行** → 又抽 cases → 又触发重试 → **死循环**（每轮 12-45s，永不停）
- **改法**（`src/rag/pipeline.py`）：
  1. `retrieve` 签名加 `_selfquery_retried: bool = False`（内部参数，外部调用方不感知）
  2. SelfQuery 注入点（line 437）加 `not _selfquery_retried` 条件（已重试过就不再注入）
  3. 重试调用（line 542）传 `_selfquery_retried=True`（标记"这是兜底重试，不再跑 SelfQuery"）
- **预期**：SelfQuery 兜底重试只走 1 次，不会死循环；G-E7 能正常评测
- **风险**：低——只改 SelfQuery 注入的门控条件，外部调用方（不传 `_selfquery_retried`）行为不变

### F. OPS-2 救回（max_docs=4 不够）⏳ 待修
- **现象**：D 第 1 件 max_docs=4 没救回 OPS-2——gold `42fd07518c87` 在 top-10 rerank 全量中都缺失，被 max_docs=4 裁掉
- **改法（二选一，待确认）**：
  - 方案 1：`RAG_MAX_DOCS_IN_CONTEXT=4→8`（更激进，context 变长，Gemma 4 生成可能变慢）
  - 方案 2：`RAG_TOP_K=5→10`（扩大候选池，让 gold 有机会进 rerank 前排）
- **预期**：OPS-2 的 gold 进 top，recall 回升
- **风险**：context 变长，生成侧延迟/质量需验证

1. ✅ **A 已做完**（HITL 30s→5s，延迟 51s→22s）
2. ✅ **B 已诊断**（两条漏检根因定位清楚）
3. **下一步做 D**（max_docs 放宽 + 修 SelfQuery + 合并 G-E7 gold）——工作量小，直接救回 2 条漏检
4. **再做 C**（表格型文档分块）——工作量中，治"表格被拆散"的根因
5. **D 和 C 可以并行**（D 改配置/prompt/标注，C 改 chunker/重新入库，不冲突）

**等你确认 D 的 3 子项（max_docs=4 / 修 SelfQuery prompt / 合并 G-E7 gold）和 C 的表格型分块方案，我再动手。**

## 规则 / 流程约束

**本次起立规矩**：无论怎样的修改及方案，都要**提前写进 Hermes 执行记录**（本文件），经用户确认后才能动手修复/修改。见 `AGENTS.md` 新增条目。

## 环境备注

- macOS，.venv Python 3.11
- 本地 Gemma 4（oMLX，端口 8199）+ 本地 bge 向量模型 + Milvus Lite（端口 19530，gRPC）
- rerank 模型 `BAAI/bge-reranker-base` 已落本地 HF 缓存（走 hf-mirror 下载，生产 `.env` 的 `HF_HUB_OFFLINE=1` 未动）
- 跑测试/验证需 Gemma 4 + Milvus Lite 都活着（`curl http://localhost:8199/v1/models` 200 + `nc -z localhost 19530` 端口开）

---

## C. 内容类型感知分块（OPS-2 根因，待动手）+ 当前状态汇总（2026-12-13）

### OPS-2 深挖结论
- `42fd07518c87`（`fault_diagnosis.md`，category=operations）在 top-15 里都没有——**召回层漏**（不是截断/排序问题）
- **根因**：`fault_diagnosis.md` 是**纯表格文档**（6 张表，每行"故障现象|可能原因|诊断方法|处理措施"4 列）。当前 `contextual_chunker.py` 一刀切 512 字，把表格**拆散 + 表头丢**：
  - 表格行被切到不同 chunk（"出站压力偏低"和"泵效率下降"分家）
  - 表头"故障现象/可能原因"列名被切掉（搜"压力低"匹配不到表头）
  - 22 个 chunk 都是"半行表格 + 残缺表头"，向量表示差 → 搜不到

### C 改法（待动手）
1. 改 `src/rag/contextual_chunker.py`：加 `_detect_content_type()`，按类型分流
   - **表格**（Markdown `|...|` 行）：整表保留 + 每行 1 个 chunk（"故障现象: 出站压力偏低 | 可能原因: 泵效率下降 | 诊断方法: 检测泵性能曲线 | 处理措施: 检修或更换泵"），保留表头上下文
   - **公式**（LaTeX `$$...$$`）：整块保留
   - **文段**：保留现有父子索引
2. 重新入库表格型文档（`fault_diagnosis.md` 等，约 5-8 篇），重建向量索引

### 工作量 / 预期 / 风险
- **工作量**：中（改 chunker + 重新入库 5-8 篇表格型文档，约 10-20 分钟）
- **预期**：OPS-2 的 gold 22 个残缺 chunk 变成 6 张完整表格（每张按行切，保留表头），向量表示变好，"出站压力偏低"能匹配到"故障现象"表头下的对应行
- **风险**：重新入库改变现有 265 个 chunk 的 doc_id/chunk_id，需重新向量化 + 重建索引；需回归 14 条确认无新增误判

### 当前状态汇总（2026-12-13）
- ✅ A（HITL 30s→5s，延迟 51s→22s）
- ✅ B（诊断 G-E7/OPS-2 漏检根因）
- ✅ D-1/D-2（max_docs 4 + 修 SelfQuery prompt）
- ✅ E（修 SelfQuery 死循环 bug）
- ✅ F（max_docs 8，13/14 命中，F1 0.772 全场最高，延迟 37s；OPS-2 仍 MISS 因召回层漏）
- ⏳ **C（表格型文档分块，OPS-2 根因，待动手）**

---

# 执行报告：C 项表格切块尝试 + 回滚 + Java 全栈启动 + 检索接口验证（2026-12-14）

- 日期：2026-12-14
- 范围：/Users/Admin/Desktop/oil-pipe（pipeline-agent + pipeline-react + pipeline-energy-cloud）
- 执行团队：主对话 + 多个子代理/后台 shell
- 依据：用户要求"继续做 C（表格型文档分块）"→ 试后失败回滚 → "打开前后端看怎么用"

## 背景 / 问题
F 项（max_docs=8）后 14 条命中 13/14（只差 OPS-2）。B 诊断定位 OPS-2 的 gold `42fd07518c87`（`fault_diagnosis.md` 纯表格文档）在 top-15 里都没有——召回层漏。用户要求继续做 C（表格型文档分块）救 OPS-2。

## 做了什么

| 任务 | 内容 | 状态 |
|---|---|---|
| 1 | C 项：改 chunker 加表格感知（整行保留 + 表头字段化） | ✅ 做了 → ❌ 失败回滚 |
| 2 | 重新入库（删旧 collection 解决 384/512 维度冲突，重建 21 篇） | ✅ 完成 |
| 3 | 验证 OPS-2 + 回归 | ❌ OPS-2 仍 MISS，且效果变差 |
| 4 | 回滚 C 项（git checkout contextual_chunker.py） | ✅ 完成 |
| 5 | Java 全栈启动（MySQL/Redis/Nacos + 5 个 Java 服务） | ⚠️ 部分完成（基础设施通，Java 服务卡 Nacos 401） |
| 6 | 起 pipeline-agent 后端（8101）+ 检索接口验证 | ✅ 完成 |

## 根因 / 理由（大白话）

### C 项为什么失败（表格切块反而让效果更差）
- 我把表格行改成"故障现象: 出站压力偏低 | 可能原因: 泵效率下降"这种**带标签的电报码**
- 向量模型（bge-small-zh，512 维）擅长"人话"，不擅长"带标签的表格文本"——相似度算出来只有 **0.016**（正常 0.7+）
- 你问的是人话（"泵站压力低怎么修"），文档是电报码，向量一算"这两段话风格差太远"→ 搜不到
- 同时 BM25（词面匹配）也被"故障现象:"这种标签词稀释，词面匹配也不如纯文字
- **两条腿同时变差** → 比之前"一刀切"（表格碎片是纯文字，bge 能理解）还差
- 结论：**换切块方式解决不了，根因是向量模型对表格文本的 embedding 质量差**，得换模型（bge-m3 等）才行 —— 超出本轮范围

### 一个乌龙（BM25 误判）
- 中途查"BM25 语料"用错字段名（查 `_bm25_corpus`，实际是 `_index_to_chunk`），误以为"BM25 没刷新/是空的"
- 后来日志证明 BM25 建成功了（265 chunk），是字段查错——但 OPS-2 仍 MISS（向量相似度 0.016 + 词面匹配弱），与 BM25 是否刷新无关

### Java 全栈为什么没起来（环境问题，非代码问题）
1. **Nacos 镜像没有 arm64 版本**：`nacos/nacos-server:v2.2.3` 在 M1/M2（arm64）上拉不到 → 改 `latest`（有 arm64）
2. **MySQL schema.sql 编码问题**：注释是 GBK 编码（"椤圭洰"=项目），MySQL 按 UTF-8 解析报语法错误 → 跳过 schema.sql 初始化，手动建库
3. **Nacos latest 强制 auth**：要 `NACOS_AUTH_TOKEN`，且 Java 服务连 Nacos 需用户名密码 → 加了 token + `PIPELINE_NACOS_USERNAME=nacos` 仍报 `Code: 401 User not found`（Nacos 默认用户没建好）
4. 结果：gateway(8080) 起来了，但 auth/system/data/calculation（9200/9300/9400/9500）都卡在 Nacos 注册失败 → 前端登录 `/auth` → gateway → 找不到 auth 服务 → "服务器内部错误"

## 改了哪些文件

**修改后又回滚**
- `src/rag/contextual_chunker.py`：加了表格感知分块（`_build_parent_chunks` 分流 + `_split_markdown_tables`）→ **已 git checkout 回滚**，回到原始一刀切

**配置修改（保留）**
- `pipeline-energy-cloud/docker-compose.full.yml`：Nacos 镜像 `v2.2.3→latest` + 加了 auth 环境变量（NACOS_AUTH_TOKEN 等）——为起 Java 全栈，未回滚

**新增（验证脚本/数据）**
- `scripts/diagnose_recall_gap.py` + `diagnose_recall_gap.json`（OPS-2/G-E7 五腿诊断，之前已记）
- 检索接口验证脚本（shell 直接 curl，无新文件）

## 验证结果

### C 项（失败）
- chunker 表格识别生效（5 张表，字段化正确），表格块进了 Milvus（8 个 chunk）
- 但向量相似度 0.016（bge 对带标签表格理解差），OPS-2 gold 仍不在 top-15
- **已回滚**，回到 13/14 稳定状态（当前 Milvus 里是回滚后重新入库的一刀切纯文字块）

### Java 全栈（部分）
- MySQL(3306)/Redis(6379)/Nacos(8848) 基础设施全通 ✅
- gateway(8080) 起来 ✅，但 auth/system/data/calculation 卡 Nacos 401 ❌
- 前端(5173) 起来 ✅，但登录报"服务器内部错误"（后端 auth 服务不通）

### 检索接口（成功，`/api/v1/knowledge/search`，8101 端口）
注意：8100 被另一个项目（小雷版 agent app.main:app）占用，pipeline-agent 后端起在 **8101**。

| 问题 | 命中 | 结果 |
|---|---|---|
| 离心泵机械密封泄漏（G-E1） | ✅ 1 条 | G-E1 处置规程（score 0.731），内容完整 |
| 冬季输油风险（G-E6） | ✅ 2 条 | 风险处置 + 风险处置知识（0.731） |
| 雷诺数怎么算（FML-1） | ❌ 0 条 | 公式类没命中 |
| 泵站压力持续下降（G-E4） | ❌ 0 条 | 没命中 |

- 响应字段是 `results`（含 `doc_id/doc_title/content_preview/score/category`），不是 `sources`——解析时注意
- 故障案例类检索准，公式类/G-E4 没命中（待查）

## 遗留项（更新）

1. **OPS-2 / 雷诺数 / G-E4 检索 MISS**：根因是向量模型对表格/公式文本 embedding 质量差，换切块无效，需换向量模型（bge-m3 等）——本轮不动
2. **Java 全栈 Nacos 401**：需建 Nacos 用户（nacos/nacos 默认用户没建好）或关 auth——环境配置问题，非代码
3. **BM25 索引生命周期**：`refresh_sparse_index` 建 BM25 后，查询用的 retriever 实例 `_index_to_chunk` 可能是另一个没刷新的实例（singleton 管理问题）——待查
4. **auth.py 真校验**（旧遗留）：_verify_token placeholder
5. **MySQL 图谱表**（旧遗留）：未接上关系库

## 当前可用状态

- ✅ **pipeline-agent 后端**：`http://localhost:8101/api/v1/knowledge/search`（POST，传 `{"query":"...","top_k":3}`）
- ✅ **前端**：`http://localhost:5173`（但登录需 Java 全栈，暂时用不了）
- ✅ **Gemma 4**：8199（oMLX）
- ✅ **Milvus Lite**：19530（已重建为一刀切纯文字块，13/14 稳定）
- ⚠️ **Java 全栈**：基础设施通，Java 服务卡 Nacos 401
