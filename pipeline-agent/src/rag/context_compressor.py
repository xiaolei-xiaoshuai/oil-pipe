"""规则版上下文压缩：按 query 关键词命中保留句子；无命中保留首句。无 LLM、零延迟。"""
from __future__ import annotations
import re
from typing import List

_SENT_SPLIT = re.compile(r"(?<=[。！？；\n.!?;])")


def _keywords(query: str) -> List[str]:
    stop = {
        "的", "了", "和", "是", "在", "与", "及", "对", "把", "有", "我", "你", "他",
        "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "is", "are",
    }
    toks = re.findall(r"[\u4e00-\u9fa5]{2,}|[a-zA-Z0-9]+", query.lower())
    out = []
    seen = set()
    for t in toks:
        if t in stop:
            continue
        if t not in seen:
            out.append(t)
            seen.add(t)
        if len(t) > 2:
            for i in range(len(t) - 1):
                bigram = t[i : i + 2]
                if bigram not in seen:
                    out.append(bigram)
                    seen.add(bigram)
    return out


# 答案要点信号词：故障处置类文档里，含这些词的句子几乎都是"原因/处置/步骤"要点，
# 必须保留，否则生成端拿不到可回答的内容（实测旧版压缩后 context 只剩 44 字符）。
_POINT_SIGNALS = (
    "原因", "处置", "处理", "步骤", "检查", "更换", "切换", "恢复", "清洗", "研磨",
    "检修", "报警", "阀", "泵", "温度", "压力", "压差", "雷诺数", "公式", "标准",
    "≥", "≤", "MPa", "℃", "m/s",
)


def compress(text: str, query: str, max_sentences: int = 8) -> str:
    if not text:
        return text
    sentences = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    if len(sentences) <= max_sentences:
        return text
    kws = _keywords(query)
    scored = []
    for i, s in enumerate(sentences):
        hits = sum(1 for k in kws if k in s.lower())
        # 要点信号句加权，确保"原因/处置/数值"句子优先保留
        signal = 2 if any(sig in s for sig in _POINT_SIGNALS) else 0
        scored.append((signal + hits, -i, s))
    scored.sort(reverse=True)
    keep = [s for _, _, s in scored[:max_sentences]]
    keep.sort(key=lambda s: text.find(s))  # 恢复原文顺序
    return "".join(keep)