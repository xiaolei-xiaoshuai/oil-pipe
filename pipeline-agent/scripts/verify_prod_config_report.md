# 固化 .env 生产配置验证（2026-12-12）

## 1. 实际加载的开关值（load_dotenv 读 .env，未手动 override）

| 开关 | 实际值 | 期望（.env 固化值） | 一致 |
|---|---|---|---|
| RAG_MULTI_QUERY | False | False | ✓ |
| RAG_DECOMPOSE | False | False | ✓ |
| RAG_HYDE | False | False | ✓ |
| RAG_GRAPH_COMMUNITY | True | True | ✓ |
| RAG_GRAPH_EDGE_VECTORS | True | True | ✓ |
| RAG_USE_RERANKING | True | True | ✓ |
| RAG_MAX_DOCS_IN_CONTEXT | 1 | 1 | ✓ |
| RAG_QUESTION_REFINE | True | True（不变） | ✓ |
| RAG_AUTO_ROUTE | True | True（不变） | ✓ |
| RAG_USE_RELEVANCE_FEEDBACK | True | True（不变） | ✓ |
| RAG_LLM_EXTRACT | True | True（不变） | ✓ |
| RAG_DISTILL_EXPERT_GRAPH | True | True（不变） | ✓ |
| RAG_SELF_QUERY | True | True（不变） | ✓ |
| RAG_CONTEXT_COMPRESS | True | True（不变） | ✓ |

rerank 状态：`Reranker` 类，`BAAI/bge-reranker-base`（CrossEncoder，本地缓存），threshold=0.5，
`RERANKER_MODE=local`，启动时 `rer._model is not None` ✓，日志"已加载重排序模型"已打印 ✓。
rerank 全程生效：14 条日志均出现 `重排序完成: 10 -> 10 条结果`（10 条候选全部过 0.5 阈值，未丢）。

> 注意：`RAG_LLM_EXTRACT/RAG_DISTILL_EXPERT_GRAPH=true` 只在**入库**时触发
> （knowledge_registry 注册 hook），本次 14 条只读检索不会重切文档，不影响检索结果。

## 2. 14 条全量评测结果（.env 生产配置，max_docs=1）

```
prod_config | recall=0.750 precision=0.786 F1=0.767
| top1命中=11/14
| avg=45.87s max=57.42s
| errors=0
```

逐样本（旧 ablation_rerank_graph max_docs=5 → 本次 prod_config max_docs=1）：

| 样本 | recall 旧→新 | precision 旧→新 | top-1 命中 |
|---|---|---|---|
| G-E1 | 1.00→1.00 | 0.33→1.00 | ✓ |
| G-E2 | 1.00→1.00 | 0.25→1.00 | ✓ |
| G-E3 | 1.00→1.00 | 0.25→1.00 | ✓ |
| G-E4 | 1.00→1.00 | 0.25→1.00 | ✓ |
| G-E5 | 1.00→1.00 | 1.00→1.00 | ✓ |
| G-E6 | 1.00→0.50 | 1.00→1.00 | ✓（gold 2 doc，top-1 口径召回必然 0.5） |
| G-E7 | 1.00→0.00 | 0.67→0.00 | ✗ top-1 错 |
| OPS-1 | 1.00→1.00 | 1.00→1.00 | ✓ |
| OPS-2 | 1.00→0.00 | 0.25→0.00 | ✗ top-1 错 |
| FML-1 | 1.00→1.00 | 0.50→1.00 | ✓ |
| FML-2 | 1.00→1.00 | 1.00→1.00 | ✓ |
| STD-1 | 1.00→1.00 | 0.33→1.00 | ✓ |
| CASE-1 | 1.00→0.00 | 0.50→0.00 | ✗ top-1 错 |
| CASE-2 | 1.00→1.00 | 1.00→1.00 | ✓ |

## 3. 与旧 ablation_rerank_graph（max_docs=5）对比

| 指标 | 旧（max_docs=5，手动 override） | 新（max_docs=1，.env 生产） | Δ |
|---|---|---|---|
| recall | 1.000 | 0.750 | -0.250 |
| precision | 0.595 | 0.786 | +0.190 |
| F1 | 0.746 | 0.767 | **+0.021** |
| top-1 命中 | 未统计 | 11/14 | — |
| avg latency | 11.17s | 45.87s | +34.70s |
| max latency | 19.00s | 57.42s | +38.42s |
| errors | 0 | 0 | 0 |

**max_docs 5→1 的影响**：precision 显著上升（0.595→0.786，Δ+0.19），F1 净提升 +0.021；
recall 下降 0.25 是**结构性**的——multi-doc gold（G-E6 2 doc、G-E7 2 doc）在 top-1 口径下
必然 recall=0.5，G-E7/OPS-2/CASE-1 三条 top-1 选错文档导致 recall=0。这不是配置回归，
是"precision 优先"策略的固有代价，且与之前调参实验"top-1-only 口径 precision 能到 0.7+"
完全一致（0.786 ≥ 0.7 ✓）。

> 延迟 +34.7s 主因：.env 里 `RAG_QUESTION_REFINE=true` 开启后，QuestionRefiner 判定多条
> 问题"不完整"触发 HITL 反问，每轮 HITL 等待 30s 超时后降级跳过（日志可见 `HITL 超时（第 1 轮），
> 降级跳过`）。这是 hooks 实际生效的副作用，旧消融脚本手动关闭了 RAG_QUESTION_REFINE 所以没这开销。

## 4. 因果类问题 graph 腿触发证据（固化配置下）

**G-E4 泵站出口压力持续下降** → graph 腿 ✓（3 条）

| rank | doc_id | 内容 |
|---|---|---|
| 1 | 1c5ae7d0a475 | 泵站出口压力持续下降根因处置规程（G-E4）（gold ✓，top-1 命中） |
| 2 | graph_1 | 因果边（0.794）：故障「泵站出口压力持续下降」的处置：更换密封件 |
| 3 | graph_2 | 社区摘要（0.7302）：监控 flow_rate 与 outlet_pressure 时压力下降→叶轮磨损→结蜡阻力增大 |
| 4 | graph_3 | 因果边（0.79）：处置：加注降凝剂 |

- `metadata.graph_results=3`，`planned_routes=['hybrid','graph']`（AUTO_ROUTE 识别因果信号）
- `agentic_trace`：hybrid quality=medium → 继续 → graph quality=high → 停止
- **图 RAG 在固化配置下确实生效**（因果边 + 社区摘要均命中，非空转）

**G-E5 集输管道水合物冰堵** → graph 腿 ✗（0 条）

- `planned_routes=['hybrid']`，top-1 命中 gold（56b057bf88c6，1.0/1.0），retrieval_quality=high
- 因果路由未触发（"有哪些形成条件、征兆和处置方法"句式未被识别为因果信号），
  但 hybrid 检索已直接命中正确文档，无需 graph 腿兜底

**CASE-1 长输管道输量下降后水力优化** → graph 腿 ✗（0 条）

- `planned_routes=['hybrid']`，top-1 选中 02b2c1119dd7（ops 类），gold 是 a5aec2d72c8f（cases 类）
- **top-1 错**：ops 类文档语义相近（"泵站运行优化"vs"水力优化和泵组调整"），rerank 把 ops 排第一
- 旧消融（max_docs=5）时 a5aec2d72c8f 能进 top-5（recall=1.00），现在 top-1 截断后 gold 直接丢
- graph 腿未触发，无法兜底

**结论**：3 条因果类里 1 条（G-E4）graph 腿生效且命中 gold，2 条（G-E5、CASE-1）graph 腿
未触发——其中 G-E5 不影响结果（hybrid 已命中），CASE-1 是本次 3 个 top-1 错之一。

## 5. 结论：固化配置能否上生产

**可以上生产**（检索侧），但有 3 个注意点：

1. **F1 高于旧消融值**（0.767 > 0.746），且与"rerank+graph 单测"结论一致：
   rerank+graph 组合在 .env 生产配置下确实优于 max_docs=5 的消融口径。
   F1 净提升 +0.021，precision +0.19，recall -0.25（multi-doc gold 的结构性损失 + 3 条 top-1 错）。

2. **top-1 命中 11/14（78.6%）**，precision 0.786 达到调参实验预测的"top-1-only 0.7+"区间，
   说明 max_docs=1 的 precision 优先策略在真实 .env 配置下成立。

3. **3 个 top-1 错样本需要人工复核**：
   - G-E7（设备维护/安全检查类）：top-1 错选 STD-1（设计压力等级），gold 是设备维护类文档
   - OPS-2（出站压力/流量不足诊断）：top-1 错选 G-E4（压力下降根因），gold 是 42fd07518c87
   - CASE-1（输量下降后水力优化）：top-1 错选 ops 类，gold 是 cases 类

   这 3 条是 multi-doc 或 ops/cases 易混淆的样本，max_docs=1 的截断让它们 recall=0。
   上生产后若用户反馈这三类问题答偏，可考虑：① 把 `RAG_MAX_DOCS_IN_CONTEXT` 调到 2
   平衡 precision/recall；② 或对 ops/cases 类问题强制走 graph 腿兜底。

4. **延迟偏高（avg 45.87s / max 57.42s）**，主因 `RAG_QUESTION_REFINE=true` 触发 HITL 反问
   每轮等 30s 超时降级。生产上线前建议评估 HITL 等待时长是否可接受，
   或把 `RAG_QUESTION_REFINE` 的 HITL 等待从 30s 调短（不影响本次评测口径，只影响响应时长）。

**总体**：固化 .env 配置在检索质量上（F1/precision）优于旧消融口径，graph 腿在 G-E4 等
因果类问题上确实生效，rerank 全程无静默降级。**检索侧可上生产**；延迟侧需确认 HITL 等待
时长符合 SLA 后再放量。
