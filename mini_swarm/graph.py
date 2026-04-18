from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections import deque
from copy import deepcopy
from typing import Any, Dict, Iterable, List


class Node(ABC):
    def __init__(self, node_id: str, combine_inputs_as_one: bool = True) -> None:
        self.id = node_id
        self.combine_inputs_as_one = combine_inputs_as_one
        self.predecessors: List["Node"] = []
        self.successors: List["Node"] = []
        self.inputs: List[Any] = []
        self.outputs: List[Any] = []

    def add_successor(self, node: "Node") -> None:
        if node not in self.successors:
            self.successors.append(node)
            node.predecessors.append(self)

    def remove_successor(self, node: "Node") -> None:
        if node in self.successors:
            self.successors.remove(node)
            node.predecessors.remove(self)

    async def execute(self) -> None:
        tasks: List[asyncio.Task[Any]] = []
        self.outputs = []

        if self.inputs:
            for item in self.inputs:
                tasks.append(asyncio.create_task(self._execute(item)))
        elif self.predecessors:
            predecessor_outputs: List[Any] = []
            for predecessor in self.predecessors:
                predecessor_outputs.extend(predecessor.outputs)
            if self.combine_inputs_as_one:
                tasks.append(asyncio.create_task(self._execute(predecessor_outputs)))
            else:
                for item in predecessor_outputs:
                    tasks.append(asyncio.create_task(self._execute(item)))
        else:
            return

        if not tasks:
            return

        results = await asyncio.gather(*tasks)
        for result in results:
            if result is None:
                continue
            if isinstance(result, list):
                self.outputs.extend(result)
            else:
                self.outputs.append(result)

    @abstractmethod
    async def _execute(self, inputs: Any) -> Any:
        raise NotImplementedError


class Graph:
    def __init__(self) -> None:
        self.nodes: Dict[str, Node] = {}
        self.input_nodes: List[Node] = []
        self.output_nodes: List[Node] = []

    def add_node(self, node: Node) -> None:
        self.nodes[node.id] = node

    def find_node(self, node_id: str) -> Node:
        return self.nodes[node_id]

    def check_cycle(self, new_node: Node, target_nodes: Iterable[Node]) -> bool:
        targets = set(target_nodes)
        if new_node in targets:
            return True
        for successor in new_node.successors:
            if self.check_cycle(successor, targets):
                return True
        return False

    def _reachable_output_ids(self) -> set[str]:
        reachable: set[str] = set()

        def visit(node: Node) -> None:
            if node.id in reachable:
                return
            reachable.add(node.id)
            for predecessor in node.predecessors:
                visit(predecessor)

        for node in self.output_nodes:
            visit(node)
        return reachable

    async def run(self, inputs: Dict[str, Any]) -> List[Any]:
        useful_node_ids = self._reachable_output_ids()
        in_degree = {
            node_id: len(
                [pred for pred in node.predecessors if pred.id in useful_node_ids]
            )
            for node_id, node in self.nodes.items()
            if node_id in useful_node_ids
        }

        for node in self.nodes.values():
            node.inputs = []
            node.outputs = []

        for input_node in self.input_nodes:
            input_node.inputs = [deepcopy(inputs)]

        ready = deque(node_id for node_id, degree in in_degree.items() if degree == 0)
        while ready:
            level_size = len(ready)
            current_layer = [self.nodes[ready.popleft()] for _ in range(level_size)]

            if level_size == 1:
                await current_layer[0].execute()
            else:
                await asyncio.gather(*(node.execute() for node in current_layer))

            for node in current_layer:
                for successor in node.successors:
                    if successor.id not in useful_node_ids:
                        continue
                    in_degree[successor.id] -= 1
                    if in_degree[successor.id] == 0:
                        ready.append(successor.id)

        final_outputs: List[Any] = []
        for output_node in self.output_nodes:
            final_outputs.extend(output_node.outputs)
        return final_outputs


class CompositeGraph(Graph):
    def __init__(self, output_node: Node) -> None:
        super().__init__()
        self.output_nodes = [output_node]
        self.add_node(output_node)
