"""Self-RAG 复杂混合问题路由回归：避免领域名词把多跳知识问答短路到 CALCULATE。"""

from __future__ import annotations

from src.rag.self_rag import RetrievalDecision, SelfRAG


def test_pure_calculation_still_short_circuits():
    decision, reason = SelfRAG._heuristic_decision("计算雷诺数是多少？")
    assert decision == RetrievalDecision.CALCULATE
    assert "计算" in reason

    decision2, _ = SelfRAG._heuristic_decision("泵组优化方案怎么算能耗")
    assert decision2 == RetrievalDecision.CALCULATE


def test_complex_mixed_question_does_not_short_circuit_calculate():
    questions = [
        (
            "某泵站机械密封泄漏抢修后运行30分钟温升超过60℃，同时发现冲洗线过滤器堵塞、"
            "叶轮磨损导致同转速扬程下降；请分析三者之间的因果链，说明应先处理哪一个、"
            "各自对应的验收标准，以及未处理会影响哪些能耗与末站压头指标？"
        ),
        (
            "管道摩阻损失超过基准10%、单位输量能耗超基准15%、末站进站压头同时偏低时，"
            "如何结合雷诺数流态判断、热油清蜡计划与8种泵组合优化，给出一套联合处置方案？"
            "需要用到哪些计算公式和判断阈值？"
        ),
        (
            "在完全湍流区，管径、输量和原油黏度变化分别怎样影响沿程摩阻和泵站所需扬程？"
            "相关工程标准对泵站出口压力偏差和运行参数波动的允许范围是如何规定的？"
        ),
    ]
    for q in questions:
        heuristic = SelfRAG._heuristic_decision(q)
        # None 表示不命中强启发式，交给 LLM 决策（默认 RETRIEVE），不再被 CALCULATE 短路
        assert heuristic is None or heuristic[0] != RetrievalDecision.CALCULATE, q[:40]
