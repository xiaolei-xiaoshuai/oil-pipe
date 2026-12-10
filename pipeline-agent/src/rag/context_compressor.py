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


def compress(text: str, query: str, max_sentences: int = 4) -> str:
    if not text:
        return text
    sentences = [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]
    if len(sentences) <= max_sentences:
        return text
    kws = _keywords(query)
    if not kws:
        return "".join(sentences[:max_sentences])
    scored = []
    for i, s in enumerate(sentences):
        hits = sum(1 for k in kws if k in s.lower())
        scored.append((hits, -i, s))
    scored.sort(reverse=True)
    keep = [s for _, _, s in scored[:max_sentences]]
    keep.sort(key=lambda s: text.find(s))
    return "".join(keep)