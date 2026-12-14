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

# 只信任语义边界清晰的 category：cases=故障案例、formulas=计算公式、standards=规范标准。
# faq/operations 与"怎么处理/如何做"问法高度重叠，实测会把 cases 类故障问题误判成 faq，
# 导致正确答案被过滤掉，因此从可过滤白名单中移除（解析器仍可识别，但不作为过滤条件）。
ALLOWED_CATEGORIES = {"cases", "formulas", "standards"}
_UNTRUSTED_CATEGORIES = {"faq", "operations"}

_PROMPT = """你是检索条件抽取器。只从问题里抽取明确的元数据过滤条件，输出严格 JSON。
category 只能是这些值之一：{categories}；抽不到就填空字符串。不要臆造。
特别注意：
- 只有问题明确提到"故障案例/案例/事故/故障处置"才归 cases；
- 提到"计算公式/公式/如何计算"才归 formulas；
- 提到"GB 国标/行业规范条文/规范标准"才归 standards。
反例（避免误判）：
- "检修报告/维护计划/检查清单/安全要求/设备维护要求"这类**报告/清单型**内容归 cases（故障处置类），**不归 standards**；
- "怎么处理/如何做/为什么/什么原因"泛指问法不代表任何类别，填""。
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