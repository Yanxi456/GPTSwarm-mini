from __future__ import annotations

import asyncio
import json
import math
import random
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Sequence

from mini_swarm.mmlu import MMLUDataset, normalize_answer, record_to_prompt
from mini_swarm.swarm import MinimalSwarm


@dataclass
class EdgeArtifact:
    edge_logits: List[float]
    edge_probs: List[float]
    connections: List[List[str]]
    train_args: Dict[str, Any]
    training_type: str
    timestamp: str


class MinimalMMLUEvaluator:
    def __init__(
        self,
        swarm: MinimalSwarm,
        dataset: MMLUDataset,
        baseline_window: int = 128,
    ) -> None:
        self.swarm = swarm
        self.dataset = dataset
        self.cursor = 0
        self.utility_history: deque[float] = deque(maxlen=baseline_window)

    def reset(self) -> None:
        self.cursor = 0

    async def evaluate_one(
        self,
        realized_graph,
        return_moving_average: bool = True,
        question_index: Optional[int] = None,
    ):
        if question_index is None:
            question_index = self.cursor % len(self.dataset)
            self.cursor += 1
        record = self.dataset[question_index]
        raw_answer = await self.swarm.arun({"task": record_to_prompt(record)}, realized_graph)
        predicted = normalize_answer(raw_answer)
        target = normalize_answer(record["correct_answer"])
        utility = 1.0 if predicted == target else 0.0

        baseline = mean(self.utility_history) if self.utility_history else utility
        self.utility_history.append(utility)

        if return_moving_average:
            return utility, baseline, question_index, predicted, target
        return utility


async def _optimize_edges_async(
    swarm: MinimalSwarm,
    evaluator: MinimalMMLUEvaluator,
    num_iterations: int = 50,
    batch_size: int = 4,
    lr: float = 0.1,
    display_freq: int = 1,
) -> List[float]:
    utilities: List[float] = []

    num_questions = len(evaluator.dataset)
    num_batches = math.ceil(num_questions / batch_size)

    for epoch in range(num_iterations):
        evaluator.reset()
        epoch_utilities: List[float] = []
        epoch_advantages: List[float] = []
        question_indices = list(range(num_questions))

        for batch_idx in range(num_batches):
            batch_question_indices = question_indices[
                batch_idx * batch_size : (batch_idx + 1) * batch_size
            ]
            batch_samples = []
            tasks = []
            for question_index in batch_question_indices:
                sample = swarm.connection_dist.realize(swarm.graph)
                batch_samples.append(sample)
                tasks.append(
                    evaluator.evaluate_one(
                        sample.graph,
                        return_moving_average=True,
                        question_index=question_index,
                    )
                )

            results = await asyncio.gather(*tasks)
            batch_utilities = [item[0] for item in results]
            baselines = [item[1] for item in results]
            utilities.extend(batch_utilities)
            epoch_utilities.extend(batch_utilities)

            accumulator = [0.0 for _ in swarm.connection_dist.edge_logits]
            advantages = []
            for utility, baseline, sample in zip(batch_utilities, baselines, batch_samples):
                advantage = utility - baseline
                advantages.append(advantage)
                epoch_advantages.append(advantage)
                for idx, gradient in enumerate(sample.gradients):
                    accumulator[idx] += advantage * gradient

            averaged = [value / len(batch_question_indices) for value in accumulator]
            swarm.connection_dist.apply_gradients(averaged, lr=lr)

            if epoch % display_freq == display_freq - 1:
                edge_probs = swarm.connection_dist.edge_probabilities()
                edge_logits = swarm.connection_dist.edge_logits
                print(
                    f"[epoch {epoch + 1}/{num_iterations} batch {batch_idx + 1}/{num_batches}] "
                    f"avg_utility={mean(batch_utilities):.3f} "
                    f"avg_baseline={mean(baselines):.3f} "
                    f"avg_advantage={mean(advantages):.3f} "
                    f"question_indices={batch_question_indices}"
                )
                print(f"  edge_logits={[round(value, 4) for value in edge_logits]}")
                print(f"  edge_probs={[round(prob, 4) for prob in edge_probs]}")
                for connection, gradient in zip(
                    swarm.connection_dist.potential_connections,
                    averaged,
                ):
                    print(
                        f"  grad {connection[0]}->{connection[1]} = {gradient:.6f}"
                    )
                for utility, baseline, question_index, predicted, target in results:
                    print(
                        f"  sample question_idx={question_index} "
                        f"pred={predicted or '<empty>'} target={target} "
                        f"utility={utility:.1f} baseline={baseline:.3f}"
                    )

        print(
            f"[epoch summary {epoch + 1}/{num_iterations}] "
            f"avg_utility={mean(epoch_utilities):.3f} "
            f"avg_advantage={mean(epoch_advantages):.3f} "
            f"num_questions={num_questions}"
        )

    return utilities


def optimize_edges(
    swarm: MinimalSwarm,
    evaluator: MinimalMMLUEvaluator,
    num_iterations: int = 50,
    batch_size: int = 4,
    lr: float = 0.1,
    display_freq: int = 1,
) -> List[float]:
    return asyncio.run(
        _optimize_edges_async(
            swarm=swarm,
            evaluator=evaluator,
            num_iterations=num_iterations,
            batch_size=batch_size,
            lr=lr,
            display_freq=display_freq,
        )
    )


async def evaluate_dataset(
    swarm: MinimalSwarm,
    dataset: MMLUDataset,
    threshold: float = 0.5,
    edge_probs: Optional[Sequence[float]] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    if edge_probs is None:
        edge_probs = swarm.connection_dist.edge_probabilities()
    if len(edge_probs) != len(swarm.connection_dist.potential_connections):
        raise ValueError(
            "Number of edge probabilities does not match current swarm topology. "
            f"expected={len(swarm.connection_dist.potential_connections)} "
            f"got={len(edge_probs)}"
        )
    edge_mask = [probability > threshold for probability in edge_probs]
    realized_graph = swarm.connection_dist.realize_mask(swarm.graph, edge_mask)

    rows = []
    correct = 0
    for index, record in enumerate(dataset.iter_records()):
        predicted = normalize_answer(
            await swarm.arun({"task": record_to_prompt(record)}, realized_graph)
        )
        target = normalize_answer(record["correct_answer"])
        is_correct = predicted == target
        rows.append(
            {
                "index": index,
                "predicted": predicted,
                "target": target,
                "correct": is_correct,
            }
        )
        if verbose:
            print(
                f"  eval question_idx={index} "
                f"pred={predicted or '<empty>'} target={target} correct={is_correct}"
            )
        correct += int(is_correct)

    accuracy = correct / len(dataset)
    return {
        "accuracy": accuracy,
        "num_questions": len(dataset),
        "edge_probs": list(edge_probs),
        "edge_mask": edge_mask,
        "rows": rows,
    }


async def evaluate_realized_graph(
    swarm: MinimalSwarm,
    dataset: MMLUDataset,
    realized_graph,
    verbose: bool = False,
) -> Dict[str, Any]:
    rows = []
    correct = 0
    for index, record in enumerate(dataset.iter_records()):
        predicted = normalize_answer(
            await swarm.arun({"task": record_to_prompt(record)}, realized_graph)
        )
        target = normalize_answer(record["correct_answer"])
        is_correct = predicted == target
        rows.append(
            {
                "index": index,
                "predicted": predicted,
                "target": target,
                "correct": is_correct,
            }
        )
        if verbose:
            print(
                f"  eval question_idx={index} "
                f"pred={predicted or '<empty>'} target={target} correct={is_correct}"
            )
        correct += int(is_correct)

    accuracy = correct / len(dataset)
    return {
        "accuracy": accuracy,
        "num_questions": len(dataset),
        "rows": rows,
    }


async def evaluate_random_baseline(
    swarm: MinimalSwarm,
    dataset: MMLUDataset,
    edge_probability: float = 0.5,
    num_trials: int = 1,
    seed: int = 7,
    verbose: bool = False,
) -> Dict[str, Any]:
    original_logits = list(swarm.connection_dist.edge_logits)
    original_state = random.getstate()
    swarm.connection_dist.edge_logits = [
        math_logit(edge_probability) for _ in original_logits
    ]

    trials = []
    try:
        for trial_index in range(num_trials):
            random.seed(seed + trial_index)
            sample = swarm.connection_dist.realize(swarm.graph)
            if verbose:
                print(f"[random trial {trial_index + 1}/{num_trials}] sampled_edges={sample.sampled_edges}")
            result = await evaluate_realized_graph(
                swarm,
                dataset,
                sample.graph,
                verbose=verbose,
            )
            result["trial"] = trial_index
            result["sampled_edges"] = sample.sampled_edges
            trials.append(result)
    finally:
        swarm.connection_dist.edge_logits = original_logits
        random.setstate(original_state)

    mean_accuracy = mean(trial["accuracy"] for trial in trials)
    return {
        "baseline": "random_connected",
        "edge_probability": edge_probability,
        "num_trials": num_trials,
        "mean_accuracy": mean_accuracy,
        "trials": trials,
    }


def math_logit(probability: float) -> float:
    probability = min(max(probability, 1e-6), 1.0 - 1e-6)
    return math.log(probability / (1.0 - probability))


def build_artifact(
    swarm: MinimalSwarm,
    train_args: Dict[str, Any],
    training_type: str = "optimized",
) -> EdgeArtifact:
    summary = swarm.connection_dist.summary()
    return EdgeArtifact(
        edge_logits=summary["edge_logits"],
        edge_probs=summary["edge_probs"],
        connections=summary["connections"],
        train_args=train_args,
        training_type=training_type,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


def save_artifact(path: Path, artifact: EdgeArtifact) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(artifact), indent=2), encoding="utf-8")


def load_artifact(path: Path) -> EdgeArtifact:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return EdgeArtifact(**payload)


def timestamp_slug(timestamp: str) -> str:
    return (
        timestamp.replace("-", "")
        .replace(":", "")
        .replace("+00:00", "Z")
        .replace(".", "_")
        .replace("T", "_")
    )


def build_timestamped_artifact_path(
    artifacts_dir: Path,
    training_type: str,
    timestamp: str,
) -> Path:
    return artifacts_dir / f"{training_type}_{timestamp_slug(timestamp)}.json"
