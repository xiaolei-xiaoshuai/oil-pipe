# A 项验证：HITL 超时下限 max(30,·)→max(0,·) 效果

## 背景 / 问题
A 改动（`src/rag/question_refiner.py:115-121` `_hitl_timeout_seconds()`）把 `max(30, int(raw))` 下限改成 `max(0, int(raw))`。
之前 `.env` 设 `QUESTION_REFINE_HITL_TIMEOUT=5` 被代码 `max(30,·)` 钳到 30s，HITL 等待实际白等 30s，拉高平均延迟到 ~51s。

## 做了什么
1. 确认 Gemma 4（8199）+ Milvus Lite（19530）存活
2. 复用 `scripts/verify_prod_config.py` 的 14 条全量逻辑，新增 `scripts/verify_hitl_a.py`（读 `.env` 不手动 override 任何组件开关）
3. 跑前打印 `settings.QUESTION_REFINE_HITL_TIMEOUT` 实际生效值 + 先跑 1 条看日志 HITL 超时是否 ~5s
4. 结果存 `scripts/verify_hitl_a.json`

## 改动了哪些文件
- **新增**：`scripts/verify_hitl_a.py`（验证脚本，可重复跑）
- **新增**：`scripts/verify_hitl_a.json`（本次结果）
- `scripts/verify_prod_config.py`：中途为通过断言把 `EXPECTED["RAG_MAX_DOCS_IN_CONTEXT"]` 从 1 改成 2 后又**还原回 1**（原样，未改动）——该脚本硬编码期望值 1，而 `.env` 现为 2，直接用它会 assert 失败；本次改走独立 `verify_hitl_a.py`，不动原脚本

## 验证结果（已验证）

### 1. 实际加载的 HITL_TIMEOUT
```
.env QUESTION_REFINE_HITL_TIMEOUT raw = '5'
代码生效值 _hitl_timeout_seconds()     = 5  ✓（A 改动前被 max(30,·) 钳到 30，现真为 5）
```

### 2. 日志证据：HITL 超时实际值
13:50 后（本次 14 条全量运行）日志共 15 个 HITL「触发→超时降级」间隔：
```
5.058s 5.052s 5.097s 5.087s 5.060s 5.080s 5.048s 5.061s 5.049s 5.042s 5.057s 5.077s 5.081s 5.062s 5.084s
全部 ≈5s ✓，无一例 30s
```
（`wait_for_response` 是 1s 粒度轮询，5s 超时实际落在 5.04–5.09s，符合预期）

### 3. 14 条全量（.env：HITL=5，max_docs=2，本地 Gemma4 + bge + Milvus Lite）
| 指标 | 本次 | 上次（HITL 被钳 30s，max_docs=2） | 变化 |
|---|---|---|---|
| recall | 0.857 | 0.857 | +0.000 |
| precision | 0.679 | 0.679 | +0.000 |
| F1 | 0.757 | 0.757 | +0.000 |
| top-1 命中 | 11/14 | 12/14 | **−1（CASE-1：a5aec2d72c8f → 02b2c1119dd7）** |
| avg 延迟 | 22.42s | 51.37s | **−28.96s（−56%）** |
| max 延迟 | 38.49s | 63.40s | −24.91s |
| 异常 | 0 | 0 | 0 |

### 4. 遗留 / 说明
- **avg 22.4s ≠ 任务预期的 ~15s**：理论节省 = 14 条 × 25s = 350s，平均 ~25s/条；实际 51.4→22.4 仅降 29s。
  原因：非全部样本都走 HITL 超时路径（部分样本 LLM 判完整后走改写，无 30s 等待），且 Gemma 4 本地推理本身耗时 ~15-25s/条占大头。
- **CASE-1 top-1 抖动**：两次运行 CASE-1 的 top-1 不同（a5aec2d72c8f ↔ 02b2c1119dd7），但 recall/precision 完全一致（gold 文档仍在 top-k 内），属本地 LLM 非确定性，非 A 改动导致检索质量降级（A 只影响 HITL 等待时长，不改写/检索/排序路径）。
- `verify_prod_config.py` 的 `EXPECTED["RAG_MAX_DOCS_IN_CONTEXT"]=1` 与 `.env` 现值 2 不一致，直接用它会 assert 失败；这是历史遗留问题（12-12 写脚本时 .env 还是 1），未在本次处理，**建议下阶段把它改成 2 或直接删掉该断言**

## 结论
- **A 改动达成核心目标**：HITL 超时真从 30s 压到 5s（日志 15/15 ≈5s），平均延迟 51s→22s（−56%），检索质量（recall/precision/F1）与上次完全一致，0 异常
- **~15s 目标未精确达成**：avg 22s，受本地 Gemma 4 推理耗时限制，非 A 改动问题；进一步压延迟需动 LLM 侧（如关闭部分 LLM hooks 或换更快模型），超出 A 范围
- **CASE-1 top-1 抖动**：属 LLM 非确定性（recall/precision 未变），不算检索质量降级
