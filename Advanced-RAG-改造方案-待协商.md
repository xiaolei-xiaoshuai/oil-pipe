# Advanced RAG 改造方案（待协商）

> 状态：**方案阶段，尚未改代码**。目的：对齐课程 L2「Advanced RAG」技术体系与本项目现状，列出差距、可选改造项与优先级，等你确认后再动手。
> 参考课程：`/Volumes/应用及项目扩展/智泊AI-2026年AGI大模型应用开发实践班-16期【系统课】/AGI大模型实践班L2阶段/11~14-基于LangChain的RAG系统优化实践`
> 项目现状基于：`pipeline-agent/src/rag/`、本地 Gemma 4（oMLX）与刚清理后的检索链路。

---

## 0. 本次已做的清理（已完成，非方案部分）

评测五指标一开始全 0，根因是**向量库里有 138 个孤儿 chunk**（doc_id 不在注册表），其中约 60 个是早期测试留下的垃圾文本（"模糊"、"内容"、"一些模糊描述"），它们把每个查询的 top-k 全占了。

- 已备份注册表到 `knowledge_base/.registry/backup-20261210-164454/`
- 已精准删除 138 个孤儿 chunk：`pipeline_knowledge` 443 → 304 chunk，孤儿归零
- 未动 `document_graph.json` / G-E7 蒸馏结果
- 验证：检索"机封泄漏 端面烧蚀"已命中正确的 G-E1 文档（`2b37f768c840`），不再被"模糊"霸榜

---

## 1. 课程 Advanced RAG 技术体系 vs 本项目现状

课程把 Advanced RAG 拆成四块：**索引优化 → 查询优化 → 检索优化 → 后检索优化**。逐项对照：

| 课程技术 | 课程做法 | 本项目现状 | 差距 |
|---|---|---|---|
| **摘要索引** | LLM 为每个文档生成摘要，摘要向量入 Chroma，命中后取回原文 | 有 `contextual_chunker` 的 contextual chunk；Graph RAG 有社区摘要向量腿 | 文档级摘要索引**缺失**（社区摘要是图社区，不是文档摘要） |
| **父子索引** | 小块检索、大块（父窗口）喂 LLM，兼顾精准与上下文完整 | `contextual_chunker` 已有 parent windows + child chunks；`Chunk.full_text` 已是父窗口 payload，`_build_context` 用 `r.full_text or r.content` | **已确认覆盖**（命中 child 回灌 parent 全文），无需改造，P0-1 可取消 |
| **假设性问题索引（HyPE）** | 为每个 chunk 生成 3 个假设问题，问题向量入索引 | `QueryRewriter` 有 `hyde`（查询侧，已启用）；入库侧 `chunk.hypothetical_questions` **生成了但没写入向量库**（grep 全库无 Milvus 写入点），且受 `RAG_ENABLE_EXPERIMENTAL_HYPE=false` 双重关闭 | **确认空转**：生成了却没索引，等于没用；P1-3 需修 |
| **元数据索引 / 自查询** | LLM 解析查询的元数据条件（分类、标签、时间），先过滤再检索 | `retrieve()` 有 `category_filter` 参数，但**没有 LLM 自查询生成器** | **缺失**：元数据过滤靠手工传参，未做 SelfQuery |
| **Multi-Query 多路召回** | LLM 生成 N 个相关问题，并行检索后汇总 | `_build_multi_query_list` → `expand(n=3)` + decompose + HyDE，`_collect_multi_query_candidates` 汇总重排 | **已覆盖**（B1/B2/B3），本次已启用 |
| **查询重写/扩展/转换** | Rewrite、Step-back 等 | `QueryRewriter.rewrite/expand/decompose/hyde` | **基本覆盖**，Step-back 抽象化缺失 |
| **混合检索** | 向量 + 关键词（BM25）结合 | `HybridRetriever`：dense 0.7 + sparse 0.3，RRF 融合 | **已覆盖** |
| **重排序 rerank** | 对召回结果重新排序 | `Reranker`（本地 bge-reranker / api / llm 三模式），阈值 0.5 | **已覆盖** |
| **上下文压缩与过滤** | 去掉无关句、压缩后喂 LLM，避免信息过载 | `question_refiner.refine_context` 有轻量压缩；`_build_context` 直接拼接 | **部分覆盖**：缺 LLM 级 ContextualCompression（逐句相关性过滤） |
| **RAG Fusion** | 多路查询结果用 RRF 融合 | 项目用 RRF 融合 dense+sparse，但**不是**多查询 RAG Fusion | 概念接近，需确认是否要按课程补 RAG Fusion |
| **RAGAS 五指标评估** | faithfulness / answer_relevancy / context_recall / context_precision / F1 | 已实现 `eval_ragas_metrics.py`，检索侧真算 + Gemma 4 judge 生成侧 | **已覆盖**（本次已跑通） |

**一句话总结**：项目的 "检索前 hooks / 混合检索 / rerank / 图 RAG / 评测" 已经对齐甚至超出课程；**真正的短板是索引侧（文档摘要索引、SelfQuery）和后检索侧（上下文压缩）**，以及这些能力的"默认开关+稳定性"问题。

---

## 2. 待协商的改造项（按优先级）

以下每一项都标注了"为什么 / 怎么做 / 风险 / 需要你决策的点"，请你勾选要做的。

### ~~P0-1　父子索引回灌验证与修复~~ —— 已核实：无需改造

- **核实结论**：`contextual_chunker.py:127` 的 `Chunk.full_text = self._build_parent_payload(parent_chunk, child_text)` 已经是父窗口 payload；`pipeline.py:1075` 的 `_build_context` 用 `r.full_text or r.content`。父子回灌**已经生效**，此项从待办中移除。
- 唯一遗留（可选）：`_build_parent_payload` 在 `use_contextual=False` 时退化为 child_text——这符合预期，不是 bug。

### P0-2　元数据索引 / SelfQuery（中等，价值高）

- **为什么**：`category_filter` 现在是手工传参，LLM 不会自动把"查规范类文档"转成 `category=standards` 的过滤条件。课程 SelfQuery 正是解决这个。
- **怎么做**：新增 `SelfQueryRetriever` 风格的 LLM 解析器：从 query 抽出 category/tags/time 等过滤条件 → 注入 `retrieve(category_filter=...)`；解析失败回退原查询。
- **风险**：LLM 误判过滤条件导致漏召回；必须做"过滤失败自动去掉条件重试"的兜底。
- **决策点**：元数据字段范围（category / tags / source / 时间）？误判兜底策略？

### P1-1　文档级摘要索引（中等）

- **为什么**：课程摘要索引解决"半结构化文档（含表格）被切碎后检索失效"。项目社区摘要是图社区级，不是文档级。
- **怎么做**：入库时为每篇文档生成摘要（Gemma 4），摘要向量入独立 collection，命中后关联回原文 chunk。
- **风险**：需重建索引、增加 LLM 调用；与现有 contextual chunk 可能功能重叠。
- **决策点**：是否真的需要文档级摘要，还是社区摘要 + contextual chunk 已够？

### P1-2　后检索上下文压缩（中等，课程重点）

- **为什么**：当前 `_build_context` 把 rerank 后的 chunk 直接拼接，可能信息过载。课程用 ContextualCompression 逐句过滤。
- **怎么做**：在 `_build_context` 前加一个可选的 LLM 压缩步骤：对每个 chunk 抽取与 query 相关的句子，去掉无关句；开关控制，失败降级原文。
- **风险**：Gemma 4 26B 逐 chunk 压缩延迟高（每个 chunk 一次 LLM 调用，约 3-8s）。
- **决策点**：是否接受延迟？还是先用规则压缩（关键词命中句）而非 LLM？

### P1-3　假设性问题索引入库侧核实（低风险）

- **为什么**：`.env` 有 `HYPE_QUESTIONS_PER_CHUNK=3`，但不确定 `index_documents` 是否真的把假设问题向量写了向量库。若只生成未写入，等于开关空转。
- **怎么做**：读 `knowledge_ingest.py` / `embeddings.py` 的入库流程，确认假设问题是否入索引；未入则补上（用 Gemma 4 生成）。
- **风险**：索引体积增大约 4 倍（每 chunk 3 个问题）。
- **决策点**：索引膨胀是否可接受？

### P2　Step-back 抽象化查询（可选）

- **为什么**：课程查询转换的一种，把具体问题抽象成高层问题再检索，适合原理类提问。
- **怎么做**：`QueryRewriter` 增加 `step_back()`，在 multi-query 里并入抽象问题。
- **风险**：对本项目这种"设备/故障/规范"具体领域问题，收益不确定。
- **决策点**：是否值得加？我倾向**暂不做**。

---

## 3. 我建议的最小改造组合（供你参考）

1. ~~P0-1 父子回灌~~ **已核实无需改**（`full_text` 回灌已生效，见第 1 节）。
2. **P0-2 SelfQuery**（附录例子 A）：直接决定"检索准不准"，风险可控。
3. **P1-2 规则版上下文压缩**（附录例子 B）：零延迟，观察 RAGAS 的 context_precision 是否提升。
4. **P1-3 修假设问题索引空转**（附录例子 C）：已确认是空转，要么按例子修好、要么关掉开关避免误导。
5. **P1-1 摘要索引 / P2 Step-back / RAG Fusion（例子 D）**：暂缓，等 P0 改造后重跑 RAGAS 再定。

---

## 4. 验收方式

每改一项，跑：

```bash
cd pipeline-agent
HF_HUB_OFFLINE=1 .venv/bin/python scripts/eval_ragas_metrics.py --limit 12 --top-k 5
```

对比改造前后的 `context_recall / context_precision / F1 / faithfulness / answer_relevancy`，用数据决定是否保留。

### 清理后基线（已跑完，作为改造前的基准）

`pipeline-agent/RAGAS评测报告-清理后.md`，9 条样本、top_k=5：

| 指标 | 清理前 | 清理后 | 变化 |
|---|---|---|---|
| context_recall | 0.000 | 0.030 | +0.030 |
| context_precision | 0.000 | 0.083 | +0.083 |
| F1 | 0.000 | 0.044 | +0.044 |
| faithfulness | 1.000* | 0.889 | 更真实（不再是全 1） |
| answer_relevancy | 0.000 | 0.444 | +0.444 |

\* 清理前 faithfulness=1.0 是因为所有答案都来自同一段"模糊"垃圾文本，judge 判定"完全基于上下文"——是假象。

**解读**：清理解决了"霸榜"问题，但检索侧指标仍低（recall 0.03 / precision 0.083）。这正说明索引侧（父子回灌、SelfQuery）和后检索侧（压缩）有改造空间。生成侧 answer_relevancy 0.444 也印证了上下文质量是瓶颈，而不是 LLM 本身。

---

## 5. 需要你回复的决策

1. 上面 P0/P1/P2 各做哪些？（建议：**P0-2 SelfQuery** + **P1-2 规则版压缩** + **P1-3 修假设问题索引**；P0-1 已核实无需改）
2. SelfQuery 的元数据字段范围（建议先只做 `category`，即 cases/faq/operations/standards/formulas）？
3. 假设问题索引：按例子 C 修好（索引膨胀 ~4 倍），还是直接关掉开关？
4. 上下文压缩先做规则版（例子 B）还是直接上 LLM 版（延迟 3-8s/chunk）？
5. 要不要连 RAG Fusion（例子 D）一起做？我倾向暂缓。

> 完整代码骨架见**附录例子 A~E**，每一项都对齐了本项目现有代码结构，确认后可直接落地。

---

## 附录：完整例子（可直接照着改的代码骨架）

> 以下示例严格对齐本项目现有代码结构（`src/rag/pipeline.py`、`src/rag/embeddings.py`、`src/config.py`），是**方案示意**，尚未写入源码。等你确认后再落地。

### 例子 A：P0-2 SelfQuery 元数据自查询

**目标**：用户问"查规范类文档允许的压力偏差"，LLM 自动抽出 `category=standards`，注入 `retrieve(category_filter=...)`。

**A1. 新增 `src/rag/self_query.py`**

```python
"""SelfQuery：用 LLM 从自然语言抽结构化元数据过滤条件。失败/异常 → 返回空过滤（降级）。"""
from __future__ import annotations
import json
import re
from typing import Any, Dict, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from src.config import settings
from src.utils import logger

# 项目现有 category 取值（见 src/models/enums.py KnowledgeCategory）
ALLOWED_CATEGORIES = {"cases", "faq", "operations", "standards", "formulas"}

_PROMPT = """你是检索条件抽取器。只从问题里抽取明确的元数据过滤条件，输出严格 JSON。
category 只能是这些值之一：{categories}；抽不到就填空字符串。不要臆造。
输出格式：{{"category": "...", "tags": [...], "time_range": "..."}}

问题：{query}
JSON："""

class SelfQueryParser:
    def __init__(self) -> None:
        self._llm: Optional[ChatOpenAI] = None
        self.enabled = bool(getattr(settings, "RAG_SELF_QUERY", False))

    @property
    def llm(self) -> ChatOpenAI:
        if self._llm is None:
            self._llm = ChatOpenAI(
                api_key=settings.OPENAI_API_KEY,
                base_url=settings.OPENAI_API_BASE,
                model=settings.LLM_MODEL,
                temperature=0,
                max_tokens=256,
            )
        return self._llm

    def parse(self, query: str) -> Dict[str, Any]:
        if not self.enabled:
            return {}
        try:
            chain = ChatPromptTemplate.from_template(_PROMPT) | self.llm | StrOutputParser()
            text = chain.invoke({"query": query, "categories": "/".join(sorted(ALLOWED_CATEGORIES))}).strip()
            m = re.search(r"\{[\s\S]*\}", text)
            if not m:
                return {}
            data = json.loads(m.group(0))
            cat = str(data.get("category") or "").strip()
            return {
                "category_filter": cat if cat in ALLOWED_CATEGORIES else None,
                "tags": data.get("tags") or [],
            }
        except Exception as exc:  # 任何失败降级为不过滤
            logger.debug("SelfQuery 解析失败，降级不过滤: {}", exc)
            return {}
```

**A2. 在 `RAGPipeline.retrieve()` 里接入**（`src/rag/pipeline.py:369` 附近，Self-RAG 决策之后）：

```python
        # 现有：decision, decision_reason = self.self_rag.should_retrieve(query)
        ...
        category_filter = category_filter  # 原有入参
        if not category_filter and decision in {RetrievalDecision.RETRIEVE, RetrievalDecision.SQL}:
            sq = get_self_query_parser().parse(query)
            category_filter = sq.get("category_filter")
            if category_filter:
                logger.info("SelfQuery 抽出过滤条件: category={}", category_filter)
```

**A3. 兜底重试**（若过滤后结果为空，去掉过滤再检索一次）——在 `retrieve()` 末尾、构造 `RAGResponse` 前：

```python
        if not rerank_results and not graph_results and not database_results and category_filter:
            logger.warning("SelfQuery 过滤后无结果，去掉 category_filter 重试")
            return self.retrieve(query, top_k=top_k, category_filter=None,
                                 skip_self_rag=True, feedback=feedback)
```

**A4. `.env` 新增开关**

```ini
RAG_SELF_QUERY=true
```

---

### 例子 B：P1-2 规则版上下文压缩（零延迟，先做这个）

**目标**：`_build_context` 拼接前，每个 chunk 只保留含 query 关键词的句子，避免信息过载。

**B1. 新增 `src/rag/context_compressor.py`**

```python
"""规则版上下文压缩：按 query 关键词命中保留句子；无命中保留首句。无 LLM、零延迟。"""
from __future__ import annotations
import re
from typing import List

_SENT_SPLIT = re.compile(r"(?<=[。！？；\n])")

def _keywords(query: str) -> List[str]:
    # 中文按 2-gram，英文按词；过滤停用词
    stop = {"的", "了", "和", "是", "在", "与", "及", "对", "把", "a", "the", "of"}
    toks = re.findall(r"[\u4e00-\u9fa5]{2,}|[a-zA-Z0-9]+", query.lower())
    out = []
    for t in toks:
        if t in stop:
            continue
        out.append(t)
        if len(t) > 2:
            out.extend(t[i:i+2] for i in range(len(t) - 1))
    return list(dict.fromkeys(out))

def compress(text: str, query: str, max_sentences: int = 4) -> str:
    if not text:
        return text
    sentences = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    if len(sentences) <= max_sentences:
        return text
    kws = _keywords(query)
    scored = []
    for i, s in enumerate(sentences):
        hits = sum(1 for k in kws if k in s.lower())
        scored.append((hits, -i, s))  # 同分时保留靠前的句子
    scored.sort(reverse=True)
    keep = [s for _, _, s in scored[:max_sentences]]
    keep.sort(key=lambda s: text.find(s))  # 恢复原文顺序
    return "".join(keep)
```

**B2. 在 `_build_context` 里启用**（`src/rag/pipeline.py:1053`，替换 parts 构造）：

```python
        from src.rag.context_compressor import compress
        use_compress = getattr(settings, "RAG_CONTEXT_COMPRESS", False)
        if quality == RetrievalQuality.HIGH:
            parts = [r.full_text or r.content for r in results]
        elif quality == RetrievalQuality.MEDIUM:
            parts = [r.full_text or r.content for r in results]
        else:
            parts = [results[0].full_text or results[0].content] if results else []
        if use_compress and parts:
            parts = [compress(p, query) for p in parts]   # ← 注意 _build_context 当前无 query 入参，需加
```

> 注意：`_build_context` 目前签名没有 `query`，需在 `retrieve()` 调用处（约 `pipeline.py:529`）把 `query` 传进去：`self._build_context(rerank_results, quality, graph_results, database_results, query=query)`。

**B3. `.env` 新增开关**

```ini
RAG_CONTEXT_COMPRESS=true
```

**B4. 验收**：对比开关前后 `context_precision` 是否提升；若下降则关掉。

---

### 例子 C：P1-3 修假设问题索引空转（把生成的问题真正写进向量库）

**现状**：`contextual_chunker.py:147` 生成 `chunk.hypothetical_questions`，但 `embeddings.py` / `vector_store.py` 没有任何地方把它们写入向量库——配置 `RAG_ENABLE_EXPERIMENTAL_HYPE=false` 又加了第二道锁。

**C1. 在 `src/rag/embeddings.py` 的批量嵌入处，把假设问题一起编码**（示意，需按实际方法调整）：

```python
        # 原：texts = [c.retrieval_text or c.content for c in chunks]
        texts = []
        for c in chunks:
            texts.append(c.retrieval_text or c.content)
            if getattr(settings, "RAG_ENABLE_EXPERIMENTAL_HYPE", False):
                texts.extend(c.hypothetical_questions or [])   # 问题向量与正文向量同 collection
```

> 代价：索引膨胀约 4 倍（每 chunk 1 正文 + 3 问题）。若不可接受，改为**独立 collection** 存问题向量，命中后映射回 chunk_id——这是更干净的做法，但改动更大。

**C2. `.env`**

```ini
RAG_ENABLE_EXPERIMENTAL_HYPE=true   # 默认 false 是第二道锁，要真正启用必须改这里
```

---

### 例子 D：RAG Fusion（若你决定补课程这一项）

**目标**：课程（二）的 RAG Fusion——对 N 个改写问题分别检索，用 RRF 融合排序（项目已有 RRF 工具，复用即可）。

**D1. 复用现有 `_rrf_fusion`**（`src/rag/hybrid_retriever.py:250` 已有 RRF 实现）：

```python
# 伪代码：在 _collect_multi_query_candidates 基础上，把每个 query 的检索结果按 RRF 融合
all_lists = []
for q in query_list:
    rs = self.retriever.retrieve(q, top_k=top_k * 2, category_filter=category_filter)
    all_lists.append(rs)
fused = self.retriever._rrf_fusion(  # 复用现成的 RRF（注意它是 dense/sparse 两路签名，需适配多路）
    *all_lists, top_k=top_k
)
```

> 风险：项目现有 `_rrf_fusion` 是 dense+sparse 二路签名，直接套多路需小改。建议确认要做再动。

---

### 例子 E：每项改造的验收命令（统一）

```bash
cd pipeline-agent
# 清理后基线已存：RAGAS评测报告-清理后.md
HF_HUB_OFFLINE=1 .venv/bin/python scripts/eval_ragas_metrics.py \
  --limit 12 --top-k 5 --out RAGAS评测报告-改造后.md

# 单项验证：SelfQuery 解析
HF_HUB_OFFLINE=1 .venv/bin/python -c "
from src.rag.self_query import get_self_query_parser
print(get_self_query_parser().parse('查规范类文档允许的压力偏差'))
"
```

> 判断标准：`context_precision` 上升且 `context_recall` 不明显下降 → 保留；否则回滚该开关。
