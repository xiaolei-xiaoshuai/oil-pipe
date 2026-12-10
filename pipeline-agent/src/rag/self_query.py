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

ALLOWED_CATEGORIES = {"cases", "faq", "operations", "standards", "formulas"}

_PROMPT = """你是检索条件抽取器。只从问题里抽取明确的元数据过滤条件，输出严格 JSON。
category 只能是这些值之一：{categories}；抽不到就填空字符串。不要臆造。
输出格式：{{"category": "...", "tags": [...]}}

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
            text = chain.invoke(
                {"query": query, "categories": "/".join(sorted(ALLOWED_CATEGORIES))}
            ).strip()
            m = re.search(r"\{[\s\S]*\}", text)
            if not m:
                return {}
            data = json.loads(m.group(0))
            cat = str(data.get("category") or "").strip()
            return {
                "category_filter": cat if cat in ALLOWED_CATEGORIES else None,
                "tags": data.get("tags") or [],
            }
        except Exception as exc:
            logger.debug("SelfQuery 解析失败，降级不过滤: {}", exc)
            return {}


_instance: Optional[SelfQueryParser] = None


def get_self_query_parser() -> SelfQueryParser:
    global _instance
    if _instance is None:
        _instance = SelfQueryParser()
    return _instance