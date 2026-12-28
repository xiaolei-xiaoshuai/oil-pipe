#!/usr/bin/env python3
"""复合问题评测准备脚本：
  1. 把生产知识库的 27 篇 .md 拷贝到 eval_tmp/complex_kb/（副本入库，生产目录与
     .registry 完全不触碰；测完删除整个 complex_kb/）
  2. 生成 40 条复合问题 golden set（每条答案横跨 2~3 篇文档），gold doc_id 按
     document_processor._generate_doc_id 同款算法（md5(绝对路径)[:12]）预先算出
跑法：
  cd pipeline-agent && .venv/bin/python eval_tmp/setup_complex_kb.py
"""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "knowledge_base"
DST = ROOT / "eval_tmp" / "complex_kb"

# --------------------------------------------------------------- 题库
# 每条: id / query / gold（complex_kb 内相对路径）/ type
Q = [
    # --- 多跳因果链（现象→根因→处置）---
    ("CX-001", "离心泵机械密封持续泄漏、端面还有烧蚀发亮的痕迹，原因怎么诊断？轻度烧蚀和深度烧蚀分别怎么处理？", ["cases/G-E1-机封泄漏端面烧蚀处置-20261011120000000001.md", "operations/fault_diagnosis.md"], "multi-hop"),
    ("CX-002", "机封冲洗液不足会引起哪些连锁故障？恢复冲洗通路之后启动，30分钟内要巡检什么指标、合格标准是多少？", ["cases/G-E1-机封泄漏端面烧蚀处置-20261011120000000001.md", "cases/G-E7-年度检修报告-202610110000000003.md"], "multi-hop"),
    ("CX-003", "泵站入口过滤器压差持续升高触发报警，怎么处置？黄色预警和强制切换的阈值分别是多少？", ["cases/G-E2-过滤器堵塞压差升高处置-20261011120000000002.md", "cases/G-E7-年度检修报告-202610110000000003.md"], "multi-hop"),
    ("CX-004", "为什么冬季过滤器堵塞会加快？投运前应做什么防护？清洗滤网用多少度的热油冲洗？", ["cases/G-E2-过滤器堵塞压差升高处置-20261011120000000002.md", "cases/G-E6-冬季输油风险-202610110000000002.md"], "multi-hop"),
    ("CX-005", "输油泵电流突增15%触发过载保护，最可能的根因是什么？怎么处置，后续安排什么周期检查？", ["cases/G-E5-客户现场因果样本-202610110000000001.md", "cases/G-E2-过滤器堵塞压差升高处置-20261011120000000002.md", "operations/fault_diagnosis.md"], "multi-hop"),
    ("CX-006", "泵站出口压力在几个小时内持续下降但流量基本不变，怎么区分缓变故障和突变故障？分别怎么处置？", ["cases/G-E4-泵站出口压力下降根因处置-20261011120000000004.md", "cases/泵站出口压力低处置方案-20261009083020924787.md"], "multi-hop"),
    ("CX-007", "叶轮磨损导致效率下降的判定指标是什么？更换叶轮之后效率能恢复到多少，实际案例里是怎么一步步诊断出来的？", ["operations/fault_diagnosis.md", "cases/G-E4-泵站出口压力下降根因处置-20261011120000000004.md"], "multi-hop"),
    ("CX-008", "管道沿程摩阻比计算值增大30%，诊断步骤是什么？确认是结蜡后有哪些处置手段？", ["operations/fault_diagnosis.md", "cases/G-E3-摩阻损失过大降负荷处置-20261011120000000003.md", "cases/管道输送阻力偏大处置-20261009084455257597.md"], "multi-hop"),
    ("CX-009", "沿程摩阻损失怎么用达西-魏斯巴赫公式计算？摩阻系数在层流、光滑区、混合区和粗糙区分别用什么公式？", ["formulas/hydraulic_formulas.md", "cases/G-E3-摩阻损失过大降负荷处置-20261011120000000003.md"], "formula+case"),
    ("CX-010", "雷诺数从湍流区滑向过渡区时摩阻系数为什么会陡增？降负荷输送时怎么把雷诺数拉回完全湍流区？", ["cases/G-E3-摩阻损失过大降负荷处置-20261011120000000003.md", "formulas/hydraulic_formulas.md"], "formula+case"),
    ("CX-011", "冬季管道结蜡导致摩阻升高，原因按重要度怎么排？高优先级的处置是什么？", ["cases/G-E6-冬季输油风险-202610110000000002.md", "cases/管道输送阻力偏大处置-20261009084455257597.md"], "compare"),
    ("CX-012", "水合物堵塞怎么判断，诊断口诀是什么？它和结蜡造成的摩阻升高怎么区分、处置有什么不同？", ["cases/水合物堵塞处置-测试-20261011.md", "cases/G-E3-摩阻损失过大降负荷处置-20261011120000000003.md"], "compare"),
    ("CX-013", "水合物形成需要同时满足哪几个条件？预防措施按成本和效果怎么排序？", ["cases/水合物堵塞处置-测试-20261011.md", "cases/G-E6-冬季输油风险-202610110000000002.md"], "multi-hop"),
    ("CX-014", "末站进站温度比设计低4~6℃，原因按重要度怎么排？末站进站压头偏低又应该先排查什么？", ["cases/G-E5-客户现场因果样本-202610110000000001.md", "cases/末站进站压头偏低处置-20261009091020769581.md"], "compare"),
    ("CX-015", "泵组优化要遵循哪些原则、满足哪些约束？多个方案电费差异很小的时候怎么决策？", ["operations/pump_optimization.md", "cases/G-E3-摩阻损失过大降负荷处置-20261011120000000003.md"], "plan"),
    ("CX-016", "ZMI480和ZMI375同型号并联、不同型号并联、多泵串联分别是什么效果？组合枚举最多多少组候选方案？", ["operations/pump_optimization.md", "formulas/hydraulic_formulas.md"], "formula+case"),
    ("CX-017", "变频调节节能的理论依据（相似定律）是什么？流量比降到0.7时能省多少？低频运行要注意什么？", ["operations/pump_optimization.md", "formulas/hydraulic_formulas.md"], "formula+case"),
    ("CX-018", "单泵故障和站内全停分别怎么处理？泵效率下降到什么程度必须更换叶轮？", ["operations/pump_optimization.md", "operations/fault_diagnosis.md"], "multi-hop"),
    ("CX-019", "单位输量能耗超基准15%说明什么问题？能耗指标的正常、警告、报警范围怎么划分？", ["cases/G-E3-摩阻损失过大降负荷处置-20261011120000000003.md", "operations/fault_diagnosis.md"], "multi-hop"),
    ("CX-020", "长输管道水力优化的完整步骤是什么？450公里、5座泵站那条管道的总扬程需求是怎么算出来的？", ["cases/case_studies.md", "formulas/hydraulic_formulas.md"], "formula+case"),
    ("CX-021", "820公里原油干线优化后单位能耗从7.32降到5.86，主要优化措施有哪些？平均泵效率提升了多少个百分点？", ["cases/energy_optimization_cases.md", "operations/pump_optimization.md"], "multi-hop"),
    ("CX-022", "管道经济流速范围是多少？流速过低会有什么危害、和冬季结蜡有什么关系？", ["standards/pipeline_standards.md", "cases/G-E6-冬季输油风险-202610110000000002.md"], "multi-hop"),
    ("CX-023", "泵站进站压力的正常范围是多少？进站压力过低说明什么问题、怎么调整？", ["standards/pipeline_standards.md", "operations/fault_diagnosis.md"], "multi-hop"),
    ("CX-024", "泵站效率怎么计算？效率低于多少算报警？泵性能测试多久做一次、判定标准是什么？", ["operations/pump_optimization.md", "operations/fault_diagnosis.md"], "multi-hop"),
    ("CX-025", "年度检修报告里过滤器堵塞和机封泄漏的根因重要度分别是多少？处置优先级怎么排？", ["cases/G-E7-年度检修报告-202610110000000003.md", "cases/G-E7-年度检修报告-20261210160754516365.md"], "multi-hop"),
    ("CX-026", "伴热电缆故障导致管段失热，原因和处置怎么安排？末站进站温度偏低的伴热功率不足问题怎么整改？", ["cases/G-E6-冬季输油风险-202610110000000002.md", "cases/G-E5-客户现场因果样本-202610110000000001.md"], "multi-hop"),
    ("CX-027", "上游脱水控制含水率对预防过滤器堵塞和水合物形成分别有什么作用？脱水后含水率目标是多少？", ["cases/水合物堵塞处置-测试-20261011.md", "cases/G-E7-年度检修报告-202610110000000003.md"], "multi-hop"),
    ("CX-028", "泵振动值超过多少要更换轴承？振动监测的周期是多久？机封到了寿命周期怎么强制管理？", ["operations/fault_diagnosis.md", "cases/G-E1-机封泄漏端面烧蚀处置-20261011120000000001.md"], "multi-hop"),
    ("CX-029", "油品密度增大会怎么影响出站压力？油品变稀（密度下降）又会导致什么现象？分别怎么诊断？", ["operations/fault_diagnosis.md", "cases/G-E4-泵站出口压力下降根因处置-20261011120000000004.md"], "compare"),
    ("CX-030", "机封启动后30分钟内巡检温升的合格标准是多少？电机轴承温度超过多少度要更换？", ["cases/G-E1-机封泄漏端面烧蚀处置-20261011120000000001.md", "operations/fault_diagnosis.md"], "multi-hop"),
    ("CX-031", "外径720mm、壁厚10mm的管道做水力计算应该用哪个直径？量纲和边界条件方面还有哪些常见误区？", ["cases/case_studies.md", "formulas/hydraulic_formulas.md"], "formula+case"),
    ("CX-032", "年电费怎么从瞬时功率一步一步算出来？方案比选时节约率怎么算？", ["formulas/hydraulic_formulas.md", "operations/pump_optimization.md"], "formula+case"),
    ("CX-033", "末站富余压力从1.2MPa降到0.3MPa为什么能省电？末站压力的安全约束边界怎么设？", ["cases/energy_optimization_cases.md", "formulas/hydraulic_formulas.md"], "formula+case"),
    ("CX-034", "壁厚计算里腐蚀裕量一般取多少？水力计算里的单位换算（流量、管径、粘度）要注意什么？", ["standards/pipeline_standards.md", "formulas/hydraulic_formulas.md"], "formula+case"),
    ("CX-035", "泵扬程特性曲线H=H0-aQ²说明什么？并联和串联时流量、扬程分别怎么变化？", ["formulas/hydraulic_formulas.md", "operations/pump_optimization.md"], "formula+case"),
    ("CX-036", "怎么用模型预测值和实测值的偏差做异常检测？一级、二级预警的阈值分别是多少？", ["operations/fault_diagnosis.md", "formulas/hydraulic_formulas.md"], "formula+case"),
    ("CX-037", "清管作业在什么条件下触发？水合物堵塞和结蜡的清管处置手段有什么不同？", ["cases/G-E3-摩阻损失过大降负荷处置-20261011120000000003.md", "cases/水合物堵塞处置-测试-20261011.md"], "compare"),
    ("CX-038", "管段摩阻较基线上浮8%以上，主要原因是哪个、占比多少？除了投加降凝剂还有什么处置？", ["cases/G-E5-客户现场因果样本-202610110000000001.md", "cases/G-E6-冬季输油风险-202610110000000002.md"], "multi-hop"),
    ("CX-039", "检修季报告里90#航空煤油管道的设计流量和末站进站压力是多少？过滤器压差从多少升到多少触发报警？", ["cases/G-E7-年度检修报告-202610110000000003.md", "cases/G-E7-年度检修报告-20261210160754516365.md"], "multi-hop"),
    ("CX-040", "夏季和冬季的运行调整策略有什么不同？冬季黏度升高会带来哪些次生故障、怎么预防？", ["operations/pump_optimization.md", "cases/G-E6-冬季输油风险-202610110000000002.md"], "multi-hop"),
]


def doc_id_of(path: Path) -> str:
    """与 document_processor._generate_doc_id 完全同款"""
    return hashlib.md5(str(path.absolute()).encode()).hexdigest()[:12]


def main() -> None:
    # ① 拷贝 .md 副本（跳过 .docx / .meta.json / .registry）
    if DST.exists():
        shutil.rmtree(DST)
    n_copy = 0
    for cat_dir in sorted(SRC.iterdir()):
        if not cat_dir.is_dir() or cat_dir.name == ".registry":
            continue
        for f in sorted(cat_dir.glob("*.md")):
            (DST / cat_dir.name).mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, DST / cat_dir.name / f.name)
            n_copy += 1
    print(f"[copy] {n_copy} 篇 .md → {DST}")

    # ② 校验 gold 路径全部存在 + 生成 golden set
    samples, id_map = [], {}
    for qid, query, golds, qtype in Q:
        resolved = []
        for rel in golds:
            p = DST / rel
            if not p.exists():
                raise SystemExit(f"gold 路径不存在: {rel}")
            d = doc_id_of(p)
            id_map[rel] = d
            resolved.append(d)
        samples.append(dict(id=qid, query=query, gold_docs=resolved, gold_files=golds, type=qtype))
    out = ROOT / "eval_tmp" / "golden_set_complex.json"
    out.write_text(json.dumps(dict(samples=samples, doc_id_map=id_map), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[golden] {len(samples)} 条复合问题 → {out}")
    print(f"[stat] gold 数分布: " + str({n: sum(1 for s in samples if len(s['gold_docs']) == n) for n in (2, 3)}))
    print(f"[stat] 类型分布: " + str({t: sum(1 for s in samples if s['type'] == t) for t in {s['type'] for s in samples}}))
    # 打印映射，便于人工核对 doc_id
    for rel, d in sorted(id_map.items()):
        print(f"  {d}  {rel}")


if __name__ == "__main__":
    main()
