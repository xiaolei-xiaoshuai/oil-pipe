# oil-pipe

管道能耗分析系统（Pipeline Energy Consumption Analysis System）。

## 项目组成

| 目录 | 说明 |
|---|---|
| `pipeline-energy-cloud/` | Java Spring Cloud Alibaba 微服务（网关 / 认证 / 数据 / 水力计算） |
| `pipeline-agent/` | Python AI 服务（FastAPI + LangGraph + RAG），详见 [pipeline-agent/README.md](pipeline-agent/README.md) |
| `pipeline-react/` / `pipeline-react-frontend/` | React/Vite 前端 |

## 重点文档

- **LangGraph Checkpoint 机制**（状态持久化 / 断点续跑 / 状态回退 / 工具调用记录 / HITL 跨进程恢复）：
  [pipeline-agent/README.md](pipeline-agent/README.md#langgraph-checkpoint-机制)
- **Checkpoint 完整分析与修复记录**：
  [Hermes执行记录-2026-12-16-LangGraph-Checkpoint完整性分析与修复方案.md](Hermes执行记录-2026-12-16-LangGraph-Checkpoint完整性分析与修复方案.md)
- **项目交接总结**：
  [Hermes执行记录-2026-12-14-项目交接总结.md](Hermes执行记录-2026-12-14-项目交接总结.md)

## 修改流程约束

任何修改/方案须先写入仓库根目录的 `Hermes执行记录-*.md`，经用户确认后再动手；
改完把验证结果补回同一份记录。见 [AGENTS.md](AGENTS.md)。
