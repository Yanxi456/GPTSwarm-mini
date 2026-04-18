from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

from mini_swarm.graph import CompositeGraph


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def logit(probability: float) -> float:
    probability = clamp(probability, 1e-6, 1.0 - 1e-6)
    return math.log(probability / (1.0 - probability))


@dataclass
class RealizedSample:
    graph: CompositeGraph
    log_prob: float
    gradients: List[float]
    sampled_edges: List[bool]


class EdgeDistribution:
    def __init__(
        self,
        potential_connections: Sequence[Tuple[str, str]],
        initial_probability: float = 0.5,
    ) -> None:
        self.potential_connections = list(potential_connections)
        self.edge_logits = [
            logit(initial_probability) for _ in self.potential_connections
        ]

    def edge_probabilities(self) -> List[float]:
        return [sigmoid(edge_logit) for edge_logit in self.edge_logits]

    def realize(self, graph: CompositeGraph) -> RealizedSample:
        realized_graph = copy.deepcopy(graph)
        log_prob = 0.0
        gradients: List[float] = []
        sampled_edges: List[bool] = []

        for (source_id, target_id), edge_logit in zip(
            self.potential_connections, self.edge_logits
        ):
            source_node = realized_graph.find_node(source_id)
            target_node = realized_graph.find_node(target_id)
            if realized_graph.check_cycle(target_node, {source_node}):
                gradients.append(0.0)
                sampled_edges.append(False)
                continue

            probability = sigmoid(edge_logit)
            is_selected = random.random() < probability
            sampled_edges.append(is_selected)

            if is_selected:
                source_node.add_successor(target_node)
                gradients.append(1.0 - probability)
                log_prob += math.log(max(probability, 1e-12))
            else:
                gradients.append(-probability)
                log_prob += math.log(max(1.0 - probability, 1e-12))

        return RealizedSample(
            graph=realized_graph,
            log_prob=log_prob,
            gradients=gradients,
            sampled_edges=sampled_edges,
        )

    def realize_mask(
        self,
        graph: CompositeGraph,
        edge_mask: Sequence[bool],
    ) -> CompositeGraph:
        realized_graph = copy.deepcopy(graph)
        for (source_id, target_id), is_enabled in zip(
            self.potential_connections, edge_mask
        ):
            if not is_enabled:
                continue
            source_node = realized_graph.find_node(source_id)
            target_node = realized_graph.find_node(target_id)
            if not realized_graph.check_cycle(target_node, {source_node}):
                source_node.add_successor(target_node)
        return realized_graph

    def apply_gradients(self, gradients: Sequence[float], lr: float) -> None:
        for idx, gradient in enumerate(gradients):
            self.edge_logits[idx] += lr * gradient

    def summary(self) -> Dict[str, Any]:
        return {
            "connections": [list(connection) for connection in self.potential_connections],
            "edge_logits": list(self.edge_logits),
            "edge_probs": self.edge_probabilities(),
        }
