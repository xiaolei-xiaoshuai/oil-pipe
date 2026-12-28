"""Milvus VARCHAR 安全写入工具。

Milvus VARCHAR 的 max_length 按**字节**计（不是字符数）。中文 UTF-8 一个字 3 字节，
按字符数截断（如 text[:4096]）会让 4096 个中文 = 12288 字节，超出 schema 限制，
导致**整批** insert 失败。本模块提供按字节截断且不切断多字节字符的安全函数。
"""

from typing import Any


def utf8_truncate(text: Any, max_bytes: int) -> str:
    """按 UTF-8 字节数安全截断，不切断多字节字符。

    - 输入 None → 空串；非 str 先 str() 归一（与旧 [:N] 切片行为兼容）。
    - 字节数不超限时原样返回（零开销路径）。
    - 超限时切到 max_bytes 再 decode(errors="ignore")，天然丢弃被切一半的
      多字节字符尾部（lead byte + 缺失续字节的残序列 decode 后为空）。
    """
    s = "" if text is None else str(text)
    raw = s.encode("utf-8")
    if len(raw) <= max_bytes:
        return s
    return raw[:max_bytes].decode("utf-8", errors="ignore")
