"""
Pipeline Agent 配置管理
版本: 2026年03月
"""

from functools import lru_cache
from typing import Literal, Optional
from urllib.parse import urlparse

import redis as redis_lib
from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置 - 从环境变量加载"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ===== 应用配置 =====
    APP_NAME: str = "Pipeline Agent"
    APP_VERSION: str = "4.1.0"
    DEBUG: bool = False

    # ===== LLM 配置 =====
    DASHSCOPE_API_KEY: Optional[str] = Field(default=None)
    OPENAI_API_KEY: str = Field(
        ...,
        validation_alias=AliasChoices("OPENAI_API_KEY", "DASHSCOPE_API_KEY"),
    )
    OPENAI_API_BASE: str = Field(default="https://api.penguinsaichat.dpdns.org/v1")
    LLM_MODEL: str = Field(default="claude-opus-4-6")
    ROUTER_MODEL: Optional[str] = Field(
        default=None,
        description="Lightweight model for routing, intent recognition, and query rewrite",
    )
    ROUTER_MODEL_SUPPORTS_TOOL_CALLING: bool = Field(
        default=True,
        description="Whether ROUTER_MODEL supports native tool calling; fallback to LLM_MODEL when false",
    )
    GRAPH_EXTRACT_MODEL: Optional[str] = Field(
        default=None,
        description="Legacy alias for graph-query extraction model; prefer GRAPH_QUERY_MODEL",
    )
    GRAPH_QUERY_MODEL: Optional[str] = Field(
        default=None,
        description="Model used for graph-query entity extraction and query-time graph parsing",
    )
    FINAL_SYNTHESIS_MODEL: Optional[str] = Field(
        default=None,
        description="High-quality model used for final answer synthesis",
    )
    LLM_TEMPERATURE: float = Field(default=0.1)
    LLM_MAX_TOKENS: int = Field(default=4096)

    # ===== 分层模型路由配置 =====
    LLM_LIGHT_MODEL: str = Field(default="claude-haiku-3-5")
    LLM_MEDIUM_MODEL: str = Field(default="claude-sonnet-4")
    LLM_HEAVY_MODEL: str = Field(default="claude-opus-4-6")

    # ===== Embedding 配置 =====
    EMBEDDING_API_KEY: str = Field(
        ...,
        validation_alias=AliasChoices("EMBEDDING_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY"),
    )
    EMBEDDING_API_BASE: str = Field(default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    EMBEDDING_MODEL: str = Field(default="text-embedding-v3")
    EMBEDDING_DIMENSION: int = Field(default=1024)
    EMBEDDING_BACKEND: Literal["api", "local"] = Field(
        default="api",
        description="Dense 向量后端：api=远端 Embedding API；local=本地 sentence-transformers 小模型（无 key 可跑）",
    )
    EMBEDDING_LOCAL_MODEL: str = Field(
        default="BAAI/bge-small-zh-v1.5",
        description="本地 embedding 模型（512 维，中文优化，区分度优于 MiniLM，CPU 可跑）",
    )

    # ===== 数据库配置 =====
    DB_HOST: str = Field(default="localhost")
    DB_PORT: int = Field(default=3306)
    DB_USER: str = Field(default="root")
    DB_PASSWORD: str = Field(...)
    DB_NAME: str = Field(default="pipeline_cloud")

    SQL_QUERY_TIMEOUT_SECONDS: int = Field(default=30)
    SQL_CONNECT_TIMEOUT_SECONDS: int = Field(default=10)
    SQL_MAX_LIMIT: int = Field(default=100)
    SQL_ALLOWED_TABLES: str = Field(
        default="t_project,t_pipeline,t_pump_station,t_oil_property,t_calculation_history,t_calculation_result,t_sensitivity_analysis,t_kg_node,t_kg_edge,t_agent_trace,t_agent_trace_event,t_hitl_record"
    )
    SQL_BLOCKED_TABLES: str = Field(
        default="sys_user,sys_role,sys_menu,sys_config,sys_dict_data,sys_dict_type,sys_logininfor,sys_oper_log"
    )

    @property
    def DATABASE_URL(self) -> str:
        return f"mysql+pymysql://{self.DB_USER}:{self.DB_PASSWORD}@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"

    @property
    def ASYNC_DATABASE_URL(self) -> str:
        return f"mysql+aiomysql://{self.DB_USER}:{self.DB_PASSWORD}@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"

    # ===== Redis 配置 =====
    REDIS_HOST: str = Field(default="localhost")
    REDIS_PORT: int = Field(default=6379)
    REDIS_PASSWORD: str = Field(default="")
    REDIS_DB: int = Field(default=0)

    @property
    def REDIS_URL(self) -> str:
        if self.REDIS_PASSWORD:
            return f"redis://:{self.REDIS_PASSWORD}@{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"
        return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"

    # ===== Milvus 配置 =====
    MILVUS_HOST: str = Field(default="localhost")
    MILVUS_PORT: int = Field(default=19530)
    MILVUS_COLLECTION: str = Field(default="pipeline_knowledge")

    # ===== Java 服务配置 =====
    JAVA_GATEWAY_URL: str = Field(default="http://localhost:8080")
    JAVA_ALLOWED_HOSTS: str = Field(default="localhost,127.0.0.1,::1")
    JAVA_AUTH_USERNAME: str = Field(default="admin")
    JAVA_AUTH_PASSWORD: str = Field(...)
    JAVA_REQUEST_TIMEOUT: int = Field(default=30)

    # ===== Workflow 持久化配置 =====
    CHECKPOINT_BACKEND: Literal["memory", "redis"] = Field(default="memory")
    CHECKPOINT_REDIS_URL: str = Field(default="redis://localhost:6379/1")
    CHECKPOINT_PENDING_TTL_SECONDS: int = Field(default=1800)

    # ===== Agent 配置 =====
    AGENT_MAX_ITERATIONS: int = Field(default=10)
    AGENT_MAX_RETRIES_PER_STEP: int = Field(default=2)
    AGENT_TIMEOUT: int = Field(default=60)
    # 主图记忆接入：会话内 ConversationMemory + 跨会话 Redis 长期记忆 + LLM 摘要
    AGENT_USE_MEMORY: bool = Field(
        default=True,
        description="将 src/memory 接入 ReAct 主图（注入长期记忆、落盘会话、按阈值摘要）",
    )
    AGENT_MEMORY_SUMMARY_THRESHOLD: int = Field(
        default=10,
        description="会话内消息数达到该阈值时触发 LLM 摘要并写入长期记忆",
    )

    # ===== Tool Search 配置 =====
    TOOL_SEARCH_ENABLED: bool = Field(default=True)
    TOOL_SEARCH_TOP_K: int = Field(default=3)
    TOOL_SEARCH_MIN_SCORE: float = Field(default=0.05)
    TOOL_SEARCH_ALLOWED_CATEGORIES: str = Field(
        default="",
        description="Comma-separated tool categories allowed in dynamic search",
    )
    TOOL_SEARCH_ALLOWED_SOURCES: str = Field(
        default="",
        description="Comma-separated tool sources allowed in dynamic search",
    )

    # ===== 工具守卫 =====
    TOOL_MAX_CALLS_PER_SESSION: int = Field(default=20)
    TOOL_MAX_CALLS_PER_TOOL: int = Field(default=10)

    # ===== RAG 配置 =====
    RAG_CHUNK_SIZE: int = Field(default=512)
    RAG_CHUNK_OVERLAP: int = Field(default=50)
    RAG_CHUNKING_METHOD: Literal["semantic", "fixed", "sentence"] = Field(default="semantic")
    RAG_TOP_K: int = Field(default=10)
    RAG_FINAL_K: int = Field(default=5)
    RAG_MAX_DOCS_IN_CONTEXT: int = Field(
        default=1,
        description="进入上下文/来源的最大不同文档数；1=只用 top-1 文档（precision 最优），0=不限制",
    )
    RAG_DENSE_WEIGHT: float = Field(default=0.7)
    RAG_SPARSE_WEIGHT: float = Field(default=0.3)
    RAG_USE_HYPE: bool = Field(default=True)
    RAG_ENABLE_EXPERIMENTAL_HYPE: bool = Field(default=False)
    RAG_USE_CONTEXTUAL: bool = Field(default=True)
    RAG_USE_CRAG: bool = Field(default=True)
    RAG_USE_SELF_RAG: bool = Field(default=True)
    RAG_USE_QUERY_REWRITE: bool = Field(default=True)
    RAG_USE_RERANKING: bool = Field(default=True)
    HYPE_QUESTIONS_PER_CHUNK: int = Field(default=3)
    RERANKER_MODEL: str = Field(default="gte-rerank")
    RERANKER_THRESHOLD: float = Field(default=0.5)
    RERANKER_MODE: Literal["api", "local", "llm"] = Field(
        default="api",
        description="api=DashScope gte-rerank; local=本地BGE模型; llm=用LLM打分",
    )

    # ===== RAG 可插拔开关（P0-③，默认全关，关闭时行为与现状逐字节一致）=====
    # 所有开关默认 False；任一开关为 True 时对应 pre-execution hook 生效；
    # hook 失败/超时自动降级跳过，不阻断主链路。
    RAG_MULTI_QUERY: bool = Field(
        default=False,
        description="检索前 hook：多路查询扩展（expand/decompose），关闭时走单条改写路径",
    )
    RAG_DECOMPOSE: bool = Field(
        default=False,
        description="检索前 hook：复合问题分解（decompose），需 RAG_MULTI_QUERY 同为 True 时生效",
    )
    RAG_HYDE: bool = Field(
        default=False,
        description="检索前 hook：在线 HyDE 假想答案生成",
    )
    RAG_QUESTION_REFINE: bool = Field(
        default=False,
        description="检索前 hook：在线 HyPE 问题完整性判断 + HITL 反问补全（B5）",
    )
    RAG_LLM_EXTRACT: bool = Field(
        default=False,
        description="入库前 hook：LLM 知识抽取（故障→原因→解法因果链、步骤顺序、知识点抽象）",
    )
    RAG_DISTILL_EXPERT_GRAPH: bool = Field(
        default=False,
        description="入库前 hook：文档图→专家图蒸馏（需 RAG_LLM_EXTRACT 同为 True 时生效）",
    )
    RAG_GRAPH_TRAVERSAL_LLM: bool = Field(
        default=False,
        description="检索前 hook：LLM-in-the-loop 图遍历（B4），替代固定因果链 top3 遍历",
    )
    RAG_AUTO_ROUTE: bool = Field(
        default=False,
        description="对话入口 hook：LLM 自动判定走 B4 图查询 / B1B2B3 检索（auto_route），关闭时走默认检索路径",
    )
    RAG_USE_RELEVANCE_FEEDBACK: bool = Field(
        default=False,
        description="检索后 hook：ENRICH 相关性反馈（Rocchio）。基于历史用户反馈（相关/不相关）"
        "对首轮检索结果做反馈增强重排；无反馈记录时 no-op，关闭时行为与现状逐字节一致",
    )
    RAG_GRAPH_COMMUNITY: bool = Field(
        default=True,
        description="检索 hook：GraphRAG 2.0 社区层。子图社区→规则摘要→本地向量粗筛；"
        "关闭时图检索退回离散步搜+BM25 回查（与现状一致），开关只影响摘要语义腿",
    )
    RAG_GRAPH_COMMUNITY_LLM_SUMMARY: bool = Field(
        default=False,
        description="社区摘要来源：True 时用 LLM 改写规则摘要为更可读的自然语言（失败降级规则摘要）；"
        "False 时纯规则拼接（可复现、无 LLM 依赖）",
    )
    RAG_GRAPH_EDGE_VECTORS: bool = Field(
        default=True,
        description="检索 hook：GraphRAG 2.1 边描述向量层（对标 ragflow relation 向量检索）。"
        "图边→因果链自然语言描述→本地向量，query 向量直接命中边；"
        "关闭 / 无边向量 / embedding 失败时 no-op，不阻断图检索主链路",
    )
    RAG_HITL_CONFIDENCE_THRESHOLD: float = Field(
        default=0.5,
        description="HITL 触发阈值：LLM 置信度低于此值时自动触发 HITL 弹窗（C 规则，保守默认）",
    )
    RAG_SELF_QUERY: bool = Field(
        default=False,
        description="Advanced RAG：SelfQuery 元数据自查询——LLM 从自然语言抽 category 等过滤条件，"
        "失败降级不过滤",
    )
    RAG_CONTEXT_COMPRESS: bool = Field(
        default=False,
        description="Advanced RAG：后检索上下文压缩——_build_context 前按 query 关键词逐 chunk 压缩句子，"
        "零延迟；失败降级原文",
    )

    # ===== Knowledge Base Ingestion =====
    KB_ALLOWED_EXTENSIONS: str = Field(default="md,txt,pdf,docx")
    KB_REQUIRED_METADATA_FIELDS: str = Field(default="title,source,category,tags")
    KB_MAX_FILE_SIZE_MB: int = Field(default=50)
    KB_DEFAULT_LANGUAGE: str = Field(default="zh-CN")

    # ===== API 配置 =====
    API_HOST: str = Field(default="0.0.0.0")
    API_PORT: int = Field(default=8100)
    API_WORKERS: int = Field(default=4)
    CORS_ALLOWED_ORIGINS: str = Field(default="http://localhost:5173,http://127.0.0.1:5173")
    SKIP_STARTUP_WARMUP: bool = Field(default=False)

    # ===== 认证配置 =====
    AUTH_REQUIRED_IN_PRODUCTION: bool = Field(default=True)
    INTERNAL_SERVICE_TOKEN: str = Field(default="")
    INTERNAL_API_KEY: str = Field(default="")
    ALLOWED_BEARER_TOKENS: str = Field(default="")
    TRUSTED_GATEWAY_IPS: str = Field(default="127.0.0.1,::1")

    # ===== 日志配置 =====
    LOG_LEVEL: str = Field(default="INFO")
    LOG_FILE: Optional[str] = Field(default="logs/agent.log")

    # ===== LangSmith 追踪 (可选) =====
    LANGCHAIN_TRACING_V2: bool = Field(default=False)
    LANGCHAIN_API_KEY: Optional[str] = Field(default=None)
    LANGCHAIN_PROJECT: str = Field(default="pipeline-agent")

    @field_validator("OPENAI_API_KEY", "EMBEDDING_API_KEY")
    @classmethod
    def _validate_required_secret(cls, value: str) -> str:
        text = str(value or "").strip()
        invalid_values = {"", "sk-xxx", "password", "changeme", "your-api-key", "sk-your-api-key"}
        if text in invalid_values:
            raise ValueError("必须通过环境变量提供真实凭据，禁止使用占位值或弱默认值")
        return text

    @model_validator(mode="after")
    def _validate_auth_and_url(self):
        weak_local_values = {"", "password", "changeme", "your-api-key", "sk-your-api-key"}
        weak_production_values = weak_local_values | {"root", "admin123"}

        if str(self.DB_PASSWORD or "").strip() in weak_local_values:
            raise ValueError("DB_PASSWORD 必须提供有效值")

        if str(self.JAVA_AUTH_PASSWORD or "").strip() in weak_local_values:
            raise ValueError("JAVA_AUTH_PASSWORD 必须提供有效值")

        if self.AUTH_REQUIRED_IN_PRODUCTION:
            if str(self.DB_PASSWORD or "").strip() in weak_production_values:
                raise ValueError("生产模式下 DB_PASSWORD 不能使用弱默认值")

            if str(self.JAVA_AUTH_PASSWORD or "").strip() in weak_production_values:
                raise ValueError("生产模式下 JAVA_AUTH_PASSWORD 不能使用弱默认值")

        if self.AUTH_REQUIRED_IN_PRODUCTION:
            if not (self.INTERNAL_SERVICE_TOKEN or self.INTERNAL_API_KEY or self.allowed_bearer_tokens):
                raise ValueError(
                    "AUTH_REQUIRED_IN_PRODUCTION=true 时，必须配置 INTERNAL_SERVICE_TOKEN/INTERNAL_API_KEY/ALLOWED_BEARER_TOKENS 中至少一种"
                )

        parsed = urlparse(self.JAVA_GATEWAY_URL)
        host = (parsed.hostname or "").strip().lower()
        if not host:
            raise ValueError("JAVA_GATEWAY_URL 缺少有效主机名")
        if self.java_allowed_hosts and host not in self.java_allowed_hosts:
            raise ValueError(f"JAVA_GATEWAY_URL 主机 {host} 不在白名单中")
        return self

    @property
    def cors_origins(self) -> list[str]:
        raw = str(self.CORS_ALLOWED_ORIGINS or "").strip()
        if not raw:
            return []
        if raw == "*":
            return ["*"]
        return [item.strip() for item in raw.split(",") if item.strip()]

    @property
    def allowed_bearer_tokens(self) -> list[str]:
        return [item.strip() for item in str(self.ALLOWED_BEARER_TOKENS or "").split(",") if item.strip()]

    @property
    def trusted_gateway_ips(self) -> list[str]:
        return [item.strip() for item in str(self.TRUSTED_GATEWAY_IPS or "").split(",") if item.strip()]

    @property
    def java_allowed_hosts(self) -> set[str]:
        return {item.strip().lower() for item in str(self.JAVA_ALLOWED_HOSTS or "").split(",") if item.strip()}

    @property
    def sql_allowed_tables(self) -> set[str]:
        return {item.strip().lower() for item in str(self.SQL_ALLOWED_TABLES or "").split(",") if item.strip()}

    @property
    def sql_blocked_tables(self) -> set[str]:
        return {item.strip().lower() for item in str(self.SQL_BLOCKED_TABLES or "").split(",") if item.strip()}

    @property
    def kb_allowed_extensions(self) -> list[str]:
        return [item.strip().lower() for item in str(self.KB_ALLOWED_EXTENSIONS or "").split(",") if item.strip()]

    @property
    def kb_required_metadata_fields(self) -> list[str]:
        return [item.strip() for item in str(self.KB_REQUIRED_METADATA_FIELDS or "").split(",") if item.strip()]

    @property
    def router_model_name(self) -> str:
        return str(self.ROUTER_MODEL or self.LLM_MODEL)

    @property
    def tool_calling_model_name(self) -> str:
        if self.ROUTER_MODEL_SUPPORTS_TOOL_CALLING:
            return self.router_model_name
        return str(self.LLM_MODEL)

    @property
    def graph_query_model_name(self) -> str:
        return str(self.GRAPH_QUERY_MODEL or self.GRAPH_EXTRACT_MODEL or self.router_model_name)

    @property
    def graph_extract_model_name(self) -> str:
        return self.graph_query_model_name

    @property
    def final_synthesis_model_name(self) -> str:
        return str(self.FINAL_SYNTHESIS_MODEL or self.LLM_MODEL)


class RAGConfig:
    """RAG Pipeline 配置类"""

    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def chunking(self) -> dict:
        return {
            "method": self.settings.RAG_CHUNKING_METHOD,
            "chunk_size": self.settings.RAG_CHUNK_SIZE,
            "chunk_overlap": self.settings.RAG_CHUNK_OVERLAP,
            "separators": ["\n\n", "\n", "。", "；", ".", ";"],
        }

    @property
    def retrieval(self) -> dict:
        return {
            "dense_weight": self.settings.RAG_DENSE_WEIGHT,
            "sparse_weight": self.settings.RAG_SPARSE_WEIGHT,
            "top_k": self.settings.RAG_TOP_K,
            "final_k": self.settings.RAG_FINAL_K,
        }

    @property
    def features(self) -> dict:
        return {
            "hype": self.settings.RAG_USE_HYPE,
            "contextual": self.settings.RAG_USE_CONTEXTUAL,
            "crag": self.settings.RAG_USE_CRAG,
            "self_rag": self.settings.RAG_USE_SELF_RAG,
            "query_rewrite": self.settings.RAG_USE_QUERY_REWRITE,
            "reranking": self.settings.RAG_USE_RERANKING,
            "question_refine": self.settings.RAG_QUESTION_REFINE,
            "multi_query": self.settings.RAG_MULTI_QUERY,
            "decompose": self.settings.RAG_DECOMPOSE,
            "hyde": self.settings.RAG_HYDE,
            "llm_extract": self.settings.RAG_LLM_EXTRACT,
            "distill_expert_graph": self.settings.RAG_DISTILL_EXPERT_GRAPH,
            "graph_traversal_llm": self.settings.RAG_GRAPH_TRAVERSAL_LLM,
            "self_query": self.settings.RAG_SELF_QUERY,
            "context_compress": self.settings.RAG_CONTEXT_COMPRESS,
        }

    @property
    def hype(self) -> dict:
        return {
            "enabled": self.settings.RAG_USE_HYPE and self.settings.RAG_ENABLE_EXPERIMENTAL_HYPE,
            "questions_per_chunk": self.settings.HYPE_QUESTIONS_PER_CHUNK,
        }

    @property
    def reranker(self) -> dict:
        return {
            "enabled": self.settings.RAG_USE_RERANKING,
            "model": self.settings.RERANKER_MODEL,
            "threshold": self.settings.RERANKER_THRESHOLD,
        }

    @property
    def pluggable(self) -> dict:
        """P0-③ 可插拔开关集合。

        每个开关独立控制对应 pre-execution hook；
        全部为 False 时 pipeline 行为与现状逐字节一致。
        """
        return {
            "multi_query": self.settings.RAG_MULTI_QUERY,
            "decompose": self.settings.RAG_DECOMPOSE,
            "hyde": self.settings.RAG_HYDE,
            "question_refine": self.settings.RAG_QUESTION_REFINE,
            "llm_extract": self.settings.RAG_LLM_EXTRACT,
            "distill_expert_graph": self.settings.RAG_DISTILL_EXPERT_GRAPH,
            "graph_traversal_llm": self.settings.RAG_GRAPH_TRAVERSAL_LLM,
            "auto_route": self.settings.RAG_AUTO_ROUTE,
            "relevance_feedback": self.settings.RAG_USE_RELEVANCE_FEEDBACK,
            "graph_community": self.settings.RAG_GRAPH_COMMUNITY,
            "graph_edge_vectors": self.settings.RAG_GRAPH_EDGE_VECTORS,
            "hitl_confidence_threshold": self.settings.RAG_HITL_CONFIDENCE_THRESHOLD,
        }


@lru_cache()
def get_settings() -> Settings:
    """获取配置单例"""
    return Settings()


@lru_cache()
def get_rag_config() -> RAGConfig:
    """获取RAG配置单例"""
    return RAGConfig(get_settings())


settings = get_settings()
rag_config = get_rag_config()


_redis_pool: Optional[redis_lib.ConnectionPool] = None


def get_redis_pool() -> redis_lib.ConnectionPool:
    """Return shared Redis connection pool (max 20 connections)."""
    global _redis_pool
    if _redis_pool is None:
        _redis_pool = redis_lib.ConnectionPool.from_url(
            get_settings().REDIS_URL,
            max_connections=20,
            decode_responses=True,
        )
    return _redis_pool


def get_redis() -> redis_lib.Redis:
    """Return a Redis client backed by the shared connection pool."""
    return redis_lib.Redis(connection_pool=get_redis_pool())