# 干净知识库 A/B 评测对比结论

- 日期：2026-12-11
- 知识库：清理后 21 篇专业文档（两份 docx + G-E1~G-E7 + operations/formulas/standards）
- golden set：14 条真实业务问题（`scripts/golden_set_curated.json`），top_k=5
- 评测脚本：`scripts/eval_ragas_metrics.py`（本地 Gemma 4 做生成 + judge）
- 两轮报告：`RAGAS评测-干净库-原始.md`、`RAGAS评测-干净库-优化后.md`

## 一、核心对比

| 指标 | 原始（直连 hybrid，无优化） | 优化后（完整链路：SelfQuery + 压缩 + HyPE） | 变化 |
|---|---|---|---|
| context_recall | 0.321（低） | **0.500（中）** | +0.179 |
| context_precision | 0.094（低） | **0.286（低）** | +0.192 |
| F1 | 0.144 | **0.327** | +0.183 |
| faithfulness | 1.000 | 1.000 | 持平 |
| answer_relevancy | 0.071 | **0.357** | +0.286 |
| answer_point_coverage | 0.000 | 0.018 | 仍极低 |
| 耗时 | 92.7s | 760.2s | ×8.2 |

## 二、结论

1. **清理知识库本身带来第一波提升**：霸榜的 README（项目部署说明）被清掉后，原始 recall 从脏库的 0.107 → 0.321（3 倍）。说明之前分数低的一大半原因是知识库混入了非业务文档，不是算法问题。
2. **三项改造带来第二波提升**：在干净库上，优化后 recall 0.321→0.500（低→中），answer_relevancy 0.071→0.357（5 倍），precision 也翻了 3 倍。改造是有效的。
3. **优化代价是延迟**：耗时从 93s 涨到 760s（8 倍），主要是 SelfQuery 空结果重试 + 多路 LLM 调用（日志中 SelfQuery 触发 25 次 / 14 样本）+ 本地 Gemma 逐条 judge。
4. **answer_point_coverage 几乎为 0**：即使 answer_relevancy 0.357，生成器仍极少完整覆盖标准答案要点。原因是检索返回的 doc_id 命中了正确文档（recall 0.5），但 `context` 是从 chunk 里拼的，未必覆盖答案的全部要点；且规则压缩会截句。这是下一阶段瓶颈。

## 三、现存主要问题（下一步方向）

- **通用文档仍霸榜**：清理后换成 `管道系统故障诊断知识`（42fd0751）成为通用 top-1，14 条里多条 top-1 是它。需进一步做"通用文档降权"或提高 rerank 阈值。
- **SelfQuery 误判 + 重试放大延迟**：category=faq 误判导致过滤后空结果重试，日志里重试频繁。需要缩小 category 取值或加置信度门槛。
- **要点覆盖率低**：需要在 `build_context` 时保证 eval 答案要点所在的 chunk 被纳入，或改生成 prompt 强制列出要点。
- **延迟过高**：可考虑 judge 用小模型 / 减少 multi-query 数量 / 缓存 SelfQuery 解析结果。

## 四、与课程标准的对照

课程阈值：recall ≥0.8 高 / 0.5~0.8 中；precision ≥0.7 高 / 0.4~0.7 中。
优化后 recall=0.500 刚进入"中"档下沿，precision=0.286 仍在"低"档。距离项目资料设定的目标
（faithfulness≥0.85 / answer_relevancy≥0.7 / recall≥0.7 / precision≥0.7）还有明显差距，
主要卡在精准度和答案要点覆盖，而非幻觉（faithfulness 已满分）。
