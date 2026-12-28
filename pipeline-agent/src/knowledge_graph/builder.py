"""Knowledge graph builder and query helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import networkx as nx
from sqlalchemy import text
from src.paths import PROJECT_ROOT, resolve_kb_root
from src.tools.database_tools import get_engine
from src.utils import logger

from .schema import EdgeType, GraphEdge, GraphNode, NodeType

# 中文标点（去空格后做子串兜底时一并剥离）
_CJK_PUNCT = "，。、；：？！《》「」“”‘’…—·~～!?"


def _norm_for_match(text: str) -> str:
    """去标点/空格 + lower，用于节点名与查询串的"宽松子串"匹配。"""
    import re

    cleaned = re.sub(r"[\s\d]+", "", text or "")
    for ch in _CJK_PUNCT:
        cleaned = cleaned.replace(ch, "")
    return cleaned.lower()


def _shared_bigrams(a: str, b: str) -> List[str]:
    """a/b 的字符 bigram 交集（去标点空格后的串）。

    对中文"泵站出口压力下降" vs 节点名"泵站出口压力持续下降"：
    前者 bigram ⊂ 后者 bigram（除"下降"前后无变化），交集非空 → 命中。
    """
    grams_a = {a[i : i + 2] for i in range(len(a) - 1)} if len(a) >= 2 else set()
    grams_b = {b[i : i + 2] for i in range(len(b) - 1)} if len(b) >= 2 else set()
    return list(grams_a & grams_b)


class KnowledgeGraphBuilder:
    """Build and query pipeline-domain knowledge graph."""

    DEFAULT_DATA_DIR = Path(__file__).parent / "data"
    DEFAULT_DOCUMENT_GRAPH_PATH = resolve_kb_root() / ".registry" / "document_graph.json"

    def __init__(self) -> None:
        self.graph = nx.DiGraph()
        self._built = False
        self._data_dir = str(self.DEFAULT_DATA_DIR)
        self._document_graph_path = str(self.DEFAULT_DOCUMENT_GRAPH_PATH)
        self._document_graph_revision = ""

    def build_from_data(
        self,
        data_dir: str = "src/knowledge_graph/data",
        document_graph_path: Optional[str] = None,
    ) -> None:
        """Build graph from local JSON files."""

        self.graph.clear()
        data_path = Path(data_dir)
        if not data_path.is_absolute():
            data_path = PROJECT_ROOT / data_path
        if document_graph_path is None:
            document_graph_path = str(self.DEFAULT_DOCUMENT_GRAPH_PATH)
        document_path = Path(document_graph_path)
        if not document_path.is_absolute():
            document_path = PROJECT_ROOT / document_path
        self._load_equipment_data(data_path / "equipment.json")
        self._load_fault_causal_data(data_path / "fault_causal.json")
        self._load_standards_data(data_path / "standards.json")
        self._load_document_graph(document_path)
        self._built = True
        self._data_dir = str(data_path)
        self._document_graph_path = str(document_path)
        self._document_graph_revision = self._read_document_graph_revision(document_path)
        logger.info(f"Knowledge graph built: nodes={self.graph.number_of_nodes()}, edges={self.graph.number_of_edges()}")
        self.sync_to_database(clear_existing=True)

    def reload_all(
        self,
        data_dir: Optional[str] = None,
        document_graph_path: Optional[str] = None,
    ) -> None:
        """Reload static graph data plus persisted document subgraphs."""

        self.build_from_data(
            data_dir=str(Path(data_dir) if data_dir else self.DEFAULT_DATA_DIR),
            document_graph_path=str(Path(document_graph_path) if document_graph_path else self.DEFAULT_DOCUMENT_GRAPH_PATH),
        )

    def add_node(self, node: GraphNode) -> None:
        self.graph.add_node(
            node.id,
            type=node.type.value,
            name=node.name,
            description=node.description,
            **node.properties,
        )

    def add_edge(self, edge: GraphEdge) -> None:
        self.graph.add_edge(
            edge.source_id,
            edge.target_id,
            type=edge.type.value,
            weight=edge.weight,
            **edge.properties,
        )

    def ensure_ready(self) -> None:
        """Build graph once on first use."""

        if self._built:
            current_revision = self._read_document_graph_revision(Path(self._document_graph_path))
            if current_revision and current_revision != self._document_graph_revision:
                logger.info("Document graph revision changed, reloading graph builder")
                self.reload_all(
                    data_dir=self._data_dir,
                    document_graph_path=self._document_graph_path,
                )
            return

        self.build_from_data(
            str(self.DEFAULT_DATA_DIR),
            str(self.DEFAULT_DOCUMENT_GRAPH_PATH),
        )

    def match_nodes_by_text(self, text: str) -> List[str]:
        """Fuzzy match node names by text tokens.

        三层召回（强→弱），去掉了原"双向子串"对中文的死板/误召：
          1) 分词 token（按 ,， 及空白）命中 description/heading/aliases
          2) 去标点空格后的宽松子串：query_norm ⊆ name_norm（如"泵站出口压力下降"命中"泵站出口压力持续下降"）
          3) bigram 交集（≥2 个共享 bigram）：处理 query 比节点名多/少几字的情况
        三层都未命中 → 不召该节点（避免"任一短 token 就匹配"的噪声）。
        """

        self.ensure_ready()
        if not text:
            return []

        tokens = [t for t in text.replace("，", " ").replace(",", " ").split() if t]
        lowered = text.lower()
        query_norm = _norm_for_match(text)
        matched: List[str] = []
        seen: Set[str] = set()

        for node_id, attrs in self.graph.nodes(data=True):
            name = str(attrs.get("name", ""))
            description = str(attrs.get("description", ""))
            aliases = attrs.get("aliases", [])
            heading_path = str(attrs.get("heading_path", attrs.get("properties", {}).get("heading_path", "")))
            name_lower = name.lower()
            name_norm = _norm_for_match(name)
            haystacks = [name_lower, description.lower(), heading_path.lower()]
            haystacks.extend(str(alias).lower() for alias in aliases if alias)

            hit = False

            # 层1：分词 token 命中（保留原行为）
            if tokens and any(
                token.lower() in haystack
                for token in tokens
                for haystack in haystacks
                if haystack
            ):
                hit = True

            # 层2：宽松子串（query 去标点后是节点名的子串）
            if not hit and query_norm and name_norm and query_norm in name_norm:
                hit = True

            # 层3：bigram 交集兜底（共享 ≥2 个 bigram，且交集占 query bigram 的比例 ≥ 1/3）
            if not hit and query_norm and name_norm and len(query_norm) >= 2:
                shared = _shared_bigrams(query_norm, name_norm)
                q_grams = {query_norm[i : i + 2] for i in range(len(query_norm) - 1)}
                if shared and len(shared) / max(len(q_grams), 1) >= 1 / 3:
                    hit = True

            if hit and node_id not in seen:
                matched.append(node_id)
                seen.add(node_id)

        return matched

    def fault_causes_from_nodes(self, candidate_node_ids: List[str]) -> List[dict]:
        """故障-原因结构化展开（纯结构操作，不含名字匹配召回）。

        从候选节点做有界回溯（≤2 跳）归一化到 FAULT 节点（去重保序）并展开
        caused_by → solved_by，附故障节点上的共享关系（shared_cause/shared_solution/
        related_fault）；结果结构与原 query_fault_causes 一致。候选由调用方给出
        （通常为向量检索命中边的 source/target——solved_by 边的端点是 cause/solution，
        fault 节点要回走 1~2 跳）：fault 直接取；cause 沿 caused_by 回走 1 跳；
        solution 沿 solved_by→caused_by 回走 2 跳；其他类型（doc/sec/concept 等）
        不参与。原 query_fault_causes(text) =
        fault_causes_from_nodes(match_nodes_by_text(text))。
        """

        self.ensure_ready()
        matched_faults: List[str] = []
        candidate_seen: Set[str] = set()
        for node_id in candidate_node_ids:
            if node_id in candidate_seen or node_id not in self.graph:
                continue
            candidate_seen.add(node_id)
            node_type = self.graph.nodes[node_id].get("type")
            if node_type == NodeType.FAULT.value:
                faults: List[str] = [node_id]
            elif node_type == NodeType.CAUSE.value:
                # fault --caused_by--> cause：入边回走 1 跳
                faults = [
                    predecessor_id
                    for predecessor_id, _, edge in self.graph.in_edges(node_id, data=True)
                    if edge.get("type") == EdgeType.CAUSED_BY.value
                ]
            elif node_type == NodeType.SOLUTION.value:
                # fault --caused_by--> cause --solved_by--> solution：入边回走 2 跳
                faults = []
                for cause_id, _, edge in self.graph.in_edges(node_id, data=True):
                    if edge.get("type") != EdgeType.SOLVED_BY.value:
                        continue
                    faults.extend(
                        fault_id
                        for fault_id, _, caused in self.graph.in_edges(cause_id, data=True)
                        if caused.get("type") == EdgeType.CAUSED_BY.value
                    )
            else:
                faults = []
            for fault_id in faults:
                if fault_id in self.graph and fault_id not in matched_faults:
                    matched_faults.append(fault_id)

        # 跨故障共享关系（G-E7 报告核心价值）：同一 fault 节点上挂的
        # shared_cause/shared_solution/related_fault 边，附在每条结果上，
        # 使"哪些故障共享这个根因/这个处置"可被直接回答。
        shared_edge_types = {
            EdgeType.SHARED_CAUSE.value,
            EdgeType.SHARED_SOLUTION.value,
            EdgeType.RELATED_FAULT.value,
        }

        def _shared_relations_for(fault_id: str) -> List[dict]:
            rels: List[dict] = []
            seen: set[str] = set()
            for nbr in list(self.graph.successors(fault_id)) + list(self.graph.predecessors(fault_id)):
                if nbr == fault_id or nbr in seen:
                    continue
                data = self.graph.get_edge_data(fault_id, nbr, default=None)
                if data is None:
                    data = self.graph.get_edge_data(nbr, fault_id, default={})
                etype = str(data.get("type", ""))
                if etype not in shared_edge_types:
                    continue
                seen.add(nbr)
                props = data.get("properties") if isinstance(data, dict) else {}
                props = props or {}
                rels.append(
                    {
                        "relation": etype,
                        "peer_id": nbr,
                        "peer": self.graph.nodes[nbr].get("name", nbr),
                        "shared_cause": props.get("shared_cause"),
                        "shared_solution": props.get("shared_solution"),
                        "note": props.get("note"),
                    }
                )
            return rels

        results: List[dict] = []
        for fault_id in matched_faults:
            fault_node = self.graph.nodes[fault_id]
            fault_display = fault_node.get("name", fault_id)
            shared = _shared_relations_for(fault_id)

            for cause_id in self.graph.successors(fault_id):
                edge = self.graph.get_edge_data(fault_id, cause_id, default={})
                if edge.get("type") != EdgeType.CAUSED_BY.value:
                    continue

                cause_node = self.graph.nodes[cause_id]
                solutions = []
                for solution_id in self.graph.successors(cause_id):
                    solved_edge = self.graph.get_edge_data(cause_id, solution_id, default={})
                    if solved_edge.get("type") != EdgeType.SOLVED_BY.value:
                        continue
                    solution_node = self.graph.nodes[solution_id]
                    solutions.append(
                        {
                            "id": solution_id,
                            "name": solution_node.get("name", solution_id),
                            "properties": {
                                key: value
                                for key, value in solution_node.items()
                                if key not in {"type", "name", "description"}
                            },
                        }
                    )

                results.append(
                    {
                        "fault_id": fault_id,
                        "fault": fault_display,
                        "cause_id": cause_id,
                        "cause": cause_node.get("name", cause_id),
                        "probability": float(edge.get("weight", 0)),
                        "evidence": edge.get("evidence_parameters", []),
                        "solutions": solutions,
                        "shared_relations": shared,
                    }
                )

        results.sort(key=lambda item: item.get("probability", 0), reverse=True)
        return results

    def query_fault_causes(self, fault_name: str) -> List[dict]:
        """Find causes and solutions for a given fault name.（旧名字匹配入口；
        检索面已切到 向量种子 + fault_causes_from_nodes，此方法仅离线评测/兜底用。）"""

        return self.fault_causes_from_nodes(self.match_nodes_by_text(fault_name))

    def equipment_chain_from_nodes(self, candidate_node_ids: List[str]) -> dict:
        """设备链路结构化展开（纯结构操作，不含名字匹配召回）。

        从候选节点做有界回溯（≤2 跳）归一化到 PIPELINE 节点并展开 pipeline
        --contains--> station --installed--> pump；结果结构与原 query_equipment_chain
        一致。候选由调用方给出（通常为向量检索命中边的 source/target——installed
        边端点是 station/pump，pipeline 要回走 1~2 跳）：pipeline 直接取；
        pump_station 沿 contains 回走 1 跳；pump 沿 installed→contains 回走 2 跳；
        其他类型不参与。原 query_equipment_chain(text) =
        equipment_chain_from_nodes(match_nodes_by_text(text))。
        """

        self.ensure_ready()
        pipeline_nodes: List[str] = []
        candidate_seen: Set[str] = set()
        for node_id in candidate_node_ids:
            if node_id in candidate_seen or node_id not in self.graph:
                continue
            candidate_seen.add(node_id)
            node_type = self.graph.nodes[node_id].get("type")
            if node_type == NodeType.PIPELINE.value:
                pipelines: List[str] = [node_id]
            elif node_type == NodeType.PUMP_STATION.value:
                # pipeline --contains--> station：入边回走 1 跳
                pipelines = [
                    predecessor_id
                    for predecessor_id, _, edge in self.graph.in_edges(node_id, data=True)
                    if edge.get("type") == EdgeType.CONTAINS.value
                ]
            elif node_type == NodeType.PUMP.value:
                # pipeline --contains--> station --installed--> pump：入边回走 2 跳
                pipelines = []
                for station_id, _, edge in self.graph.in_edges(node_id, data=True):
                    if edge.get("type") != EdgeType.INSTALLED.value:
                        continue
                    pipelines.extend(
                        pipeline_id
                        for pipeline_id, _, contained in self.graph.in_edges(station_id, data=True)
                        if contained.get("type") == EdgeType.CONTAINS.value
                    )
            else:
                pipelines = []
            for pipeline_id in pipelines:
                if pipeline_id in self.graph and pipeline_id not in pipeline_nodes:
                    pipeline_nodes.append(pipeline_id)

        if not pipeline_nodes:
            return {"pipeline": None, "pump_stations": []}

        pipeline_id = pipeline_nodes[0]
        chain = {"pipeline": self._node_view(pipeline_id), "pump_stations": []}

        for station_id in self.graph.successors(pipeline_id):
            edge = self.graph.get_edge_data(pipeline_id, station_id, default={})
            if edge.get("type") != EdgeType.CONTAINS.value:
                continue

            station = self._node_view(station_id)
            station["pumps"] = []

            for pump_id in self.graph.successors(station_id):
                pump_edge = self.graph.get_edge_data(station_id, pump_id, default={})
                if pump_edge.get("type") != EdgeType.INSTALLED.value:
                    continue
                station["pumps"].append(self._node_view(pump_id))

            chain["pump_stations"].append(station)

        return chain

    def query_equipment_chain(self, pipeline_text: str) -> dict:
        """Return pipeline -> station -> pump chain.（旧名字匹配入口；
        检索面已切到 向量种子 + equipment_chain_from_nodes，此方法仅离线评测/兜底用。）"""

        return self.equipment_chain_from_nodes(self.match_nodes_by_text(pipeline_text))

    def standards_from_nodes(self, candidate_node_ids: List[str]) -> List[dict]:
        """标准引用结构化展开（纯结构操作，不含名字匹配召回）。

        从候选节点做有界回溯（≤1 跳）归一化到 STANDARD 节点，再沿 SPECIFIES
        前向展开；结果结构与原 find_related_standards 一致（每条 = 一个标准的
        一个 specifies 目标）。候选由调用方给出（通常为向量检索命中边的
        source/target——specifies 边端点是 standard 或 parameter/fault）：
        standard 直接取；parameter/其他节点沿 specifies 入边回溯 1 跳；其他
        类型不参与。原 find_related_standards(text) =
        standards_from_nodes(match_nodes_by_text(text))。
        """

        self.ensure_ready()
        standard_ids: List[str] = []
        candidate_seen: Set[str] = set()
        for node_id in candidate_node_ids:
            if node_id in candidate_seen or node_id not in self.graph:
                continue
            candidate_seen.add(node_id)
            node_type = self.graph.nodes[node_id].get("type")
            standards: List[str] = (
                [node_id]
                if node_type == NodeType.STANDARD.value
                else [
                    source_id
                    for source_id, _, edge in self.graph.in_edges(node_id, data=True)
                    if edge.get("type") == EdgeType.SPECIFIES.value
                ]
            )
            for std_id in standards:
                if std_id in self.graph and std_id not in standard_ids:
                    standard_ids.append(std_id)

        standards: List[dict] = []
        visited: Set[str] = set()

        for standard_id in standard_ids:
            if standard_id in visited:
                continue
            visited.add(standard_id)

            node = self.graph.nodes[standard_id]
            for target_id, _, edge in self.graph.out_edges(standard_id, data=True):
                if edge.get("type") != EdgeType.SPECIFIES.value:
                    continue
                standards.append(
                    {
                        "id": standard_id,
                        "name": node.get("name", standard_id),
                        "threshold": edge.get("threshold"),
                        "parameter": self.graph.nodes[target_id].get("name", target_id),
                    }
                )

        return standards

    def find_related_standards(self, parameter_text: str) -> List[dict]:
        """Find standards related to parameter-like nodes.（旧名字匹配入口；
        检索面已切到 向量种子 + standards_from_nodes，此方法仅离线评测/兜底用。）"""

        return self.standards_from_nodes(self.match_nodes_by_text(parameter_text))

    def get_subgraph_for_visualization(self, center_node: str, depth: int = 2) -> dict:
        """Return nodes/edges payload for graph visualization.

        节点/边带重要性（对标 ragflow）：
        - 节点附加 pagerank（PageRank 重要性，0~1；无预存降级基线 0.1）
        - 边附加 pagerank（取两端点较小者，短板决定边的重要性）
        前端据此渲染节点大小/边粗细/社区簇，检索时该结构信息同时
        编码在边向量描述里（graph_rank 离线预存，非检索时现算）。
        """

        self.ensure_ready()
        if center_node not in self.graph:
            return {"nodes": [], "edges": []}

        from src.knowledge_graph.graph_rank import entity_importance

        nodes: Dict[str, dict] = {}
        edges: List[dict] = []
        frontier = {center_node}
        visited = {center_node}

        for _ in range(max(depth, 1)):
            next_frontier: Set[str] = set()
            for node_id in frontier:
                neighbors = set(self.graph.successors(node_id)) | set(self.graph.predecessors(node_id))
                for neighbor in neighbors:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_frontier.add(neighbor)
            frontier = next_frontier

        importance = {node_id: entity_importance(node_id) for node_id in visited}

        for node_id in visited:
            nodes[node_id] = {**self._node_view(node_id), "pagerank": round(importance[node_id], 3)}

        for source_id in visited:
            for target_id in self.graph.successors(source_id):
                if target_id not in visited:
                    continue
                edge = self.graph.get_edge_data(source_id, target_id, default={})
                edges.append(
                    {
                        "source": source_id,
                        "target": target_id,
                        "type": edge.get("type", ""),
                        "weight": edge.get("weight", 1.0),
                        "pagerank": round(min(importance[source_id], importance[target_id]), 3),
                    }
                )

        return {"nodes": list(nodes.values()), "edges": edges}

    def query_fuzzy(self, text: str, depth: int = 2, limit: int = 3) -> dict:
        """Return fuzzy matched nodes plus a visualization-ready subgraph."""

        self.ensure_ready()
        matched_ids = self.match_nodes_by_text(text)
        if not matched_ids:
            return {
                "message": f"未找到与 '{text}' 相关的知识图谱信息。",
                "matched_nodes": [],
                "center_node": None,
                "visualization": {"nodes": [], "edges": []},
                "total_matches": 0,
            }

        limited_ids = matched_ids[: max(limit, 1)]
        matched_nodes = [self._node_view(node_id) for node_id in limited_ids]
        center_node = limited_ids[0]
        visualization = self.get_subgraph_for_visualization(center_node, depth=depth)

        return {
            "message": f"已匹配 {len(matched_ids)} 个图谱节点，当前展示 {len(visualization.get('nodes', []))} 个节点的关联子图。",
            "matched_nodes": matched_nodes,
            "center_node": center_node,
            "visualization": visualization,
            "total_matches": len(matched_ids),
        }

    def sync_to_database(self, clear_existing: bool = True) -> None:
        """Sync in-memory graph to MySQL tables."""

        node_sql = text(
            """
            INSERT INTO t_kg_node
                (node_id, node_type, name, description, properties, create_time, update_time)
            VALUES
                (:node_id, :node_type, :name, :description, CAST(:properties AS JSON), NOW(), NOW())
            ON DUPLICATE KEY UPDATE
                node_type = VALUES(node_type),
                name = VALUES(name),
                description = VALUES(description),
                properties = VALUES(properties),
                update_time = NOW()
            """
        )
        edge_sql = text(
            """
            INSERT INTO t_kg_edge
                (source_id, target_id, edge_type, weight, properties, create_time)
            VALUES
                (:source_id, :target_id, :edge_type, :weight, CAST(:properties AS JSON), NOW())
            """
        )
        try:
            engine = get_engine()
            with engine.begin() as conn:
                if clear_existing:
                    conn.execute(text("DELETE FROM t_kg_edge"))
                    conn.execute(text("DELETE FROM t_kg_node"))

                for node_id, attrs in self.graph.nodes(data=True):
                    conn.execute(
                        node_sql,
                        {
                            "node_id": node_id,
                            "node_type": str(attrs.get("type", "")),
                            "name": str(attrs.get("name", node_id)),
                            "description": str(attrs.get("description", "")),
                            "properties": json.dumps(
                                {
                                    key: value
                                    for key, value in attrs.items()
                                    if key not in {"type", "name", "description"}
                                },
                                ensure_ascii=False,
                            ),
                        },
                    )

                edge_seen: Set[tuple[str, str, str]] = set()
                for source_id, target_id, attrs in self.graph.edges(data=True):
                    edge_type = str(attrs.get("type", ""))
                    key = (source_id, target_id, edge_type)
                    if key in edge_seen:
                        continue
                    edge_seen.add(key)
                    conn.execute(
                        edge_sql,
                        {
                            "source_id": source_id,
                            "target_id": target_id,
                            "edge_type": edge_type,
                            "weight": float(attrs.get("weight", 1.0)),
                            "properties": json.dumps(
                                {
                                    k: v
                                    for k, v in attrs.items()
                                    if k not in {"type", "weight"}
                                },
                                ensure_ascii=False,
                            ),
                        },
                    )
            logger.info("Knowledge graph synced to database")
        except Exception as exc:
            logger.warning("Knowledge graph DB sync failed, keeping previous DB state: {}", exc)

    def _load_document_graph(self, file_path: Path) -> None:
        """Load persisted document subgraphs from the knowledge-base registry."""

        if not file_path.exists():
            return

        try:
            payload = self._load_json(file_path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Document graph load failed: {}", exc)
            return

        documents = payload.get("documents", {})
        for item in documents.values():
            for node in item.get("nodes", []):
                self._add_serialized_node(node)
            for edge in item.get("edges", []):
                self._add_serialized_edge(edge)

    def _add_serialized_node(self, node: Dict[str, Any]) -> None:
        node_id = str(node.get("id", "")).strip()
        if not node_id:
            return

        properties = dict(node.get("properties") or {})
        self.graph.add_node(
            node_id,
            type=str(node.get("type", "")),
            name=str(node.get("name", node_id)),
            description=str(node.get("description", "")),
            **properties,
        )

    def _add_serialized_edge(self, edge: Dict[str, Any]) -> None:
        source_id = str(edge.get("source_id", "")).strip()
        target_id = str(edge.get("target_id", "")).strip()
        if not source_id or not target_id:
            return
        if source_id not in self.graph or target_id not in self.graph:
            return

        properties = dict(edge.get("properties") or {})
        self.graph.add_edge(
            source_id,
            target_id,
            type=str(edge.get("type", "")),
            weight=float(edge.get("weight", 1.0) or 1.0),
            **properties,
        )

    @staticmethod
    def _read_document_graph_revision(file_path: Path) -> str:
        if not file_path.exists():
            return ""
        try:
            stat = file_path.stat()
            return f"{stat.st_mtime_ns}:{stat.st_size}"
        except Exception:
            return ""

    def _load_equipment_data(self, file_path: Path) -> None:
        if not file_path.exists():
            return

        data = self._load_json(file_path)
        for pipeline in data.get("pipelines", []):
            pipeline_id = pipeline["id"]
            self.add_node(
                GraphNode(
                    id=pipeline_id,
                    type=NodeType.PIPELINE,
                    name=pipeline.get("name", pipeline_id),
                    properties={"length_km": pipeline.get("length_km")},
                )
            )

            oil = pipeline.get("oil_property")
            if oil:
                oil_id = oil["id"]
                self.add_node(
                    GraphNode(
                        id=oil_id,
                        type=NodeType.OIL_PROPERTY,
                        name=oil.get("name", oil_id),
                        properties={"density": oil.get("density"), "viscosity": oil.get("viscosity")},
                    )
                )
                self.add_edge(GraphEdge(source_id=pipeline_id, target_id=oil_id, type=EdgeType.TRANSPORTS))

            for station in pipeline.get("pump_stations", []):
                station_id = station["id"]
                self.add_node(
                    GraphNode(
                        id=station_id,
                        type=NodeType.PUMP_STATION,
                        name=station.get("name", station_id),
                        properties={"index": station.get("index")},
                    )
                )
                self.add_edge(GraphEdge(source_id=pipeline_id, target_id=station_id, type=EdgeType.CONTAINS))

                for pump in station.get("pumps", []):
                    pump_id = pump["id"]
                    self.add_node(
                        GraphNode(
                            id=pump_id,
                            type=NodeType.PUMP,
                            name=pump.get("name", pump_id),
                            properties={"model": pump.get("model"), "head": pump.get("head")},
                        )
                    )
                    self.add_edge(GraphEdge(source_id=station_id, target_id=pump_id, type=EdgeType.INSTALLED))

    def _load_fault_causal_data(self, file_path: Path) -> None:
        if not file_path.exists():
            return

        data = self._load_json(file_path)
        for fault in data.get("faults", []):
            fault_id = fault["id"]
            self.add_node(
                GraphNode(
                    id=fault_id,
                    type=NodeType.FAULT,
                    name=fault.get("name", fault_id),
                    properties={"affected_parameters": fault.get("affected_parameters", [])},
                )
            )

            for cause in fault.get("causes", []):
                cause_id = cause["id"]
                self.add_node(
                    GraphNode(
                        id=cause_id,
                        type=NodeType.CAUSE,
                        name=cause.get("name", cause_id),
                        properties={"evidence_parameters": cause.get("evidence_parameters", [])},
                    )
                )
                self.add_edge(
                    GraphEdge(
                        source_id=fault_id,
                        target_id=cause_id,
                        type=EdgeType.CAUSED_BY,
                        weight=float(cause.get("probability", 0)),
                        properties={"evidence_parameters": cause.get("evidence_parameters", [])},
                    )
                )

                for solution in cause.get("solutions", []):
                    solution_id = solution["id"]
                    self.add_node(
                        GraphNode(
                            id=solution_id,
                            type=NodeType.SOLUTION,
                            name=solution.get("name", solution_id),
                            properties={
                                "cost": solution.get("cost"),
                                "downtime": solution.get("downtime"),
                            },
                        )
                    )
                    self.add_edge(
                        GraphEdge(
                            source_id=cause_id,
                            target_id=solution_id,
                            type=EdgeType.SOLVED_BY,
                        )
                    )

            for parameter in fault.get("affected_parameters", []):
                parameter_id = f"param_{parameter}"
                self.add_node(
                    GraphNode(
                        id=parameter_id,
                        type=NodeType.PARAMETER,
                        name=parameter,
                    )
                )
                self.add_edge(GraphEdge(source_id=fault_id, target_id=parameter_id, type=EdgeType.AFFECTS))

    def _load_standards_data(self, file_path: Path) -> None:
        if not file_path.exists():
            return

        data = self._load_json(file_path)
        for standard in data.get("standards", []):
            std_id = standard["id"]
            self.add_node(
                GraphNode(
                    id=std_id,
                    type=NodeType.STANDARD,
                    name=standard.get("name", std_id),
                    properties={"code": standard.get("code")},
                )
            )

            for item in standard.get("specifies", []):
                parameter_name = item.get("parameter")
                parameter_id = f"param_{parameter_name}"
                if parameter_id not in self.graph:
                    self.add_node(
                        GraphNode(
                            id=parameter_id,
                            type=NodeType.PARAMETER,
                            name=parameter_name,
                        )
                    )
                self.add_edge(
                    GraphEdge(
                        source_id=std_id,
                        target_id=parameter_id,
                        type=EdgeType.SPECIFIES,
                        weight=1.0,
                        properties={"threshold": item.get("threshold")},
                    )
                )

    @staticmethod
    def _load_json(path: Path) -> dict:
        with path.open("r", encoding="utf-8-sig") as file:
            return json.load(file)

    def _node_view(self, node_id: str) -> dict:
        attrs = self.graph.nodes[node_id]
        return {
            "id": node_id,
            "type": attrs.get("type"),
            "name": attrs.get("name", node_id),
            "description": attrs.get("description", ""),
            "properties": {
                key: value
                for key, value in attrs.items()
                if key not in {"type", "name", "description"}
            },
        }


_BUILDER: Optional[KnowledgeGraphBuilder] = None


def get_knowledge_graph_builder() -> KnowledgeGraphBuilder:
    """Return singleton knowledge graph builder."""

    global _BUILDER
    if _BUILDER is None:
        _BUILDER = KnowledgeGraphBuilder()
        _BUILDER.ensure_ready()
    return _BUILDER
