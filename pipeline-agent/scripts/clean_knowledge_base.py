#!/usr/bin/env python3
"""一次性清理：把测试/非业务文档移出知识库并从注册表移除。

只做文件移动 + 注册表编辑，不碰向量库（随后由 index_documents_report(recreate=True) 重建）。
- 物理文件移到 knowledge_base/.trash-clean/<时间戳>/ 保留原目录结构
- documents.json 移除对应 doc_id
- document_graph.json 里对应节点的 documents 映射清理（若存在）
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KB = ROOT / "knowledge_base"
REG = KB / ".registry"

REMOVE_IDS = [
    "d72846effdd7",  # 4月1日测试2
    "07329df9117f",  # 知识库录入演示专业文件
    "f13a68437e7a",  # 智能案例(README，霸榜元凶)
    "626b9b9ad909",  # 知识库录入功能测试
    "2f3178b51887",  # 知识库录入功能测试
    "73da68f6c3f2",  # 小故事（向量化测试.docx）
    "7121beb91e41",  # T-A A3 纯内容文档
    "2499db42a848",  # T-C 基线普通文档
    "ae0731557590",  # 知识库录入测试文档
    "0e496eff19e4",  # 测试文档
    "2f839342aa6f",  # T-A A4 LLM降级测试文档
]


def main() -> int:
    reg_path = REG / "documents.json"
    data = json.loads(reg_path.read_text(encoding="utf-8"))
    docs = data["documents"]

    ts = __import__("time").strftime("%Y%m%d-%H%M%S")
    trash = KB / ".trash-clean" / ts
    moved: list[str] = []
    missing: list[str] = []

    for doc_id in REMOVE_IDS:
        item = docs.get(doc_id)
        if not item:
            missing.append(doc_id)
            continue
        rel = item.get("relative_path", "")
        src = KB / rel
        if src.exists():
            dst = trash / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            moved.append(rel)
        else:
            missing.append(f"{doc_id}(file missing: {rel})")
        docs.pop(doc_id, None)
        # 清 sidecar
        sidecar = KB / (rel + ".meta.json")
        if sidecar.exists():
            dst = trash / (rel + ".meta.json")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(sidecar), str(dst))

    reg_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    # document_graph.json: 只清理 documents 映射里被删的 doc_id，不动节点/边（随后图谱重建会全量刷新）
    dg_path = REG / "document_graph.json"
    if dg_path.exists():
        dg = json.loads(dg_path.read_text(encoding="utf-8"))
        gdocs = dg.get("documents", {})
        before = len(gdocs)
        for doc_id in REMOVE_IDS:
            gdocs.pop(doc_id, None)
        dg["documents"] = gdocs
        dg_path.write_text(json.dumps(dg, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"document_graph: {before} -> {len(gdocs)} documents")

    print(f"moved files: {len(moved)}")
    for m in moved:
        print("  -", m)
    if missing:
        print("missing/skipped:")
        for m in missing:
            print("  -", m)
    print(f"registry documents now: {len(docs)}")
    print(f"trash dir: {trash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
