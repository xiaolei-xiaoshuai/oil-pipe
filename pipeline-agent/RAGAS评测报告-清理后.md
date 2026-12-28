# RAG 应用评估报告（RAGAS 五指标）

- 日期：2026-12-10 16:48
- 样本：9 条（自动生成 golden set）；top_k=5
- 检索器：单路 hybrid（BM25+向量 RRF），**不做多路融合**
- 耗时：212.8s

## 检索侧指标（真实计算，无 LLM）

| 指标 | 均值 | 等级（课程标准） | 说明 |
|---|---|---|---|
| context_recall | 0.030 | 低 | top-k 命中 gold 文档的比例（覆盖关键信息） |
| context_precision | 0.083 | 低 | top-k 中属于 gold 的占比（纯净度） |
| F1 | 0.044 | - | 精确率与召回率调和平均（课程难比时的综合分） |

## 生成侧指标（本地 Gemma 4 / oMLX judge）

| 指标 | 值 | 说明 |
|---|---|---|
| faithfulness | 0.889（Gemma 4 judge） | 答案是否完全基于上下文（逐句核对，防幻觉） |
| answer_relevancy | 0.444（Gemma 4 judge） | 答案是否直接回答原问题 |

## 逐样本明细

| query | gold | top-1 | 命中 | recall | precision | F1 | faithfulness | answer_relevancy |
|---|---|---|---|---|---|---|---|---|
| 泵站出口压力低处 | 7d79437de1c1 | 56b057bf | ✗ | 0.0 | 0.0 | 0.0 | 1.0 | 1.0 |
| 管道输送阻力偏大 | 1b7c13f6ceba | 5c351266 | ✗ | 0.0 | 0.0 | 0.0 | 1.0 | 1.0 |
| 月日测试 | d72846effdd7 | 56b057bf | ✗ | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| 知识库录入演示专 | 07329df9117f | 56b057bf | ✗ | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 知识库录入功能测 | 626b9b9ad909 | 56b057bf | ✗ | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| 机封泄漏 端面烧蚀 | expert-only | 2b37f768 | ✗ | 0.0 | 0.0 | 0.0 | 1.0 | 1.0 |
| 泵站出口压力下降 处置 | 7d79437de1c1,1b7c13f6ceba,0326ea0c8685,04430bda72fa,f10556fa8a41,2b37f768c840,1c5ae7d0a475,5c351266e819,56b057bf88c6,bc8ddc028bf4,20b77ddfc180 | 56b057bf | ✓ | 0.273 | 0.75 | 0.4 | 1.0 | 1.0 |
| 雷诺数 计算 | 228841109a14 | 56b057bf | ✗ | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 |
| 泵站 | 02b2c1119dd7 | 5c351266 | ✗ | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 |

## 结论与优化方向（课程「检索优先、生成增强」路径）
- 检索侧 context_recall=0.030（低）、context_precision=0.083（低）； 若两者难比，看 F1=0.044。
- 生成侧 faithfulness=0.889、answer_relevancy=0.444（Gemma 4 judge）。
- 按课程「先固根基再求精进」：recall 低 → 检索器未覆盖关键文档，可加查询改写 / 混合检索权重；precision 低 → top-k 引入噪声，可加重排序 / 收紧 top_k / 调 chunk 大小。
- 五指标闭环：检索侧 recall/precision/F1 + 生成侧 faithfulness/answer_relevancy，均由本地 Gemma 4（oMLX）驱动，无外部 LLM key。