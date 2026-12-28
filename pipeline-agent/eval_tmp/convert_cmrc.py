#!/usr/bin/env python3
"""CMRC2018 dev → 临时第二知识库 + 120 条 golden set（测完即删，与正式库完全隔离）。

产出：
  eval_tmp/cmrc_kb/cases/doc_XXXX.md   848 段落，每段一个 md 文件
      （DocumentProcessor.load_all_documents 只扫类别子目录，文件必须放在 cases/ 下）
  eval_tmp/golden_set_cmrc.json    120 条问答样本（gold_docs = 段落 doc_id）

doc_id 规则与 src/rag/document_processor.py:_generate_doc_id 完全一致：
  md5(absolute_path)[:12] —— 因此 golden set 里的 gold_docs 直接可命中索引后的 chunk。
"""
import hashlib
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "cmrc_data" / "cmrc2018_dev.json"
KB_DIR = HERE / "cmrc_kb" / "cases"
GOLD_OUT = HERE / "golden_set_cmrc.json"
N_QUESTIONS = 120
SEED = 20261224


def doc_id_for(path: Path) -> str:
    """与 DocumentProcessor._generate_doc_id 逐字节一致（md5 of absolute path, first 12 hex）。"""
    return hashlib.md5(str(path.absolute()).encode()).hexdigest()[:12]


def main() -> None:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    assert isinstance(data, list) and data, "CMRC 数据格式异常"
    KB_DIR.mkdir(parents=True, exist_ok=True)

    for f in KB_DIR.glob("doc_*.md"):
        f.unlink()
    for f in (HERE / "cmrc_kb").glob("doc_*.md"):  # 清理旧布局（根目录直放）的残留
        f.unlink()

    samples = []
    for i, para in enumerate(data):
        ppath = KB_DIR / f"doc_{i:04d}.md"
        title = (para.get("title") or f"cmrc_{i}").replace("\n", " ").strip()
        text = para["context_text"].strip()
        ppath.write_text(f"# {title}\n\n{text}\n", encoding="utf-8")
        did = doc_id_for(ppath)
        for q in para["qas"]:
            answers = []
            for a in q["answers"]:
                a = str(a).strip()
                if a and a not in answers:
                    answers.append(a)
            if not answers:
                continue
            samples.append(
                {
                    "id": q["query_id"],
                    "query": q["query_text"].strip(),
                    "para_idx": i,
                    "gold_docs": [did],
                    "answer_points": answers,
                }
            )

    # 分层采样：每段最多 1 题，覆盖尽量多的段落，固定种子可复现
    rng = random.Random(SEED)
    rng.shuffle(samples)
    picked, used_paras = [], set()
    for s in samples:
        if s["para_idx"] in used_paras:
            continue
        used_paras.add(s["para_idx"])
        picked.append(s)
        if len(picked) >= N_QUESTIONS:
            break
    # 段落级采样不够时，放宽为允许同段第二题
    if len(picked) < N_QUESTIONS:
        for s in samples:
            if s in picked:
                continue
            picked.append(s)
            if len(picked) >= N_QUESTIONS:
                break

    for s in picked:
        s.pop("para_idx")
        s["category"] = "cmrc"

    out = {
        "version": "cmrc2018-dev-eval-tmp",
        "description": "CMRC2018 dev 抽样临时 golden set：能力评测用，非管道领域；测完连同 cmrc_kb 一起删除",
        "samples": picked,
    }
    GOLD_OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    n_docs = len(list(KB_DIR.glob("doc_*.md")))
    print(f"段落文件: {n_docs} → {KB_DIR}")
    print(f"golden set: {len(picked)} 条 → {GOLD_OUT}")
    print(f"覆盖段落数: {len(set(s['gold_docs'][0] for s in picked))}")
    print(f"样本示例: {json.dumps(picked[0], ensure_ascii=False)[:300]}")


if __name__ == "__main__":
    main()
