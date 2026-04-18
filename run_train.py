from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mini_swarm.evaluator import (
    MinimalMMLUEvaluator,
    build_timestamped_artifact_path,
    build_artifact,
    optimize_edges,
    save_artifact,
)
from mini_swarm.mmlu import MMLUDataset
from mini_swarm.swarm import MinimalSwarm


DEFAULT_ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "latest_edges.json"


def resolve_default_data_root() -> Path:
    candidates = [
        PROJECT_ROOT.parent / "datasets" / "MMLU" / "data",
        PROJECT_ROOT.parent / "GPTSwarm" / "datasets" / "MMLU" / "data",
        PROJECT_ROOT.parent / "GPTSwarm" / "experiments" / "data" / "min_mmlu_logic.csv",
        PROJECT_ROOT / "data" / "min_mmlu_logic.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


DEFAULT_DATA_ROOT = resolve_default_data_root()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GPTSwarm-mini edge probabilities.")
    parser.add_argument("--split", default="dev", choices=["dev", "val", "test"])
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--num-iterations", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--initial-prob", type=float, default=0.5)
    parser.add_argument("--num-truthful-agents", type=int, default=1)
    parser.add_argument("--num-adversarial-agents", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--baseline-window", type=int, default=128)
    parser.add_argument("--display-freq", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shuffle-seed", type=int, default=888)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--download-mmlu", action="store_true", help="Download and extract real MMLU if the expected split directories are missing.")
    parser.add_argument("--force-download", action="store_true", help="Redownload the MMLU tarball even if it already exists.")
    parser.add_argument("--artifact-path", type=Path, default=DEFAULT_ARTIFACT_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    dataset = MMLUDataset(
        root_dir=args.data_root,
        split=args.split,
        limit=args.limit,
        shuffle_seed=args.shuffle_seed,
        auto_download=args.download_mmlu,
        force_download=args.force_download,
    )
    swarm = MinimalSwarm(
        model_name=args.model_name,
        initial_probability=args.initial_prob,
        num_truthful_agents=args.num_truthful_agents,
        num_adversarial_agents=args.num_adversarial_agents,
    )
    evaluator = MinimalMMLUEvaluator(
        swarm=swarm,
        dataset=dataset,
        baseline_window=args.baseline_window,
    )

    optimize_edges(
        swarm=swarm,
        evaluator=evaluator,
        num_iterations=args.num_iterations,
        batch_size=args.batch_size,
        lr=args.lr,
        display_freq=args.display_freq,
    )

    train_args = {
        "split": args.split,
        "model_name": swarm.model_name,
        "training_semantics": "epoch_full_dataset_minibatch",
        "num_iterations": args.num_iterations,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "initial_prob": args.initial_prob,
        "num_truthful_agents": args.num_truthful_agents,
        "num_adversarial_agents": args.num_adversarial_agents,
        "seed": args.seed,
        "threshold": args.threshold,
        "baseline_window": args.baseline_window,
        "limit": args.limit,
        "shuffle_seed": args.shuffle_seed,
        "data_root": str(args.data_root),
    }
    training_type = "optimized"
    artifact = build_artifact(
        swarm=swarm,
        train_args=train_args,
        training_type=training_type,
    )
    save_artifact(args.artifact_path, artifact)
    timestamped_artifact_path = build_timestamped_artifact_path(
        args.artifact_path.parent,
        training_type=training_type,
        timestamp=artifact.timestamp,
    )
    save_artifact(timestamped_artifact_path, artifact)

    print(f"Saved artifact to {args.artifact_path}")
    print(f"Saved timestamped artifact to {timestamped_artifact_path}")
    print(f"Edge probabilities: {[round(value, 4) for value in artifact.edge_probs]}")


if __name__ == "__main__":
    main()
