from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mini_swarm.evaluator import evaluate_dataset, evaluate_random_baseline, load_artifact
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


def parse_edge_probs(raw: str | None):
    if not raw:
        return None
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate GPTSwarm-mini on MMLU.")
    parser.add_argument("--split", default="val", choices=["dev", "val", "test"])
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--mode", default="optimized", choices=["optimized", "random_connected"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--num-truthful-agents", type=int, default=1)
    parser.add_argument("--num-adversarial-agents", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shuffle-seed", type=int, default=888)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--random-edge-prob", type=float, default=0.5)
    parser.add_argument("--random-trials", type=int, default=3)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--download-mmlu", action="store_true", help="Download and extract real MMLU if the expected split directories are missing.")
    parser.add_argument("--force-download", action="store_true", help="Redownload the MMLU tarball even if it already exists.")
    parser.add_argument("--artifact-path", type=Path, default=DEFAULT_ARTIFACT_PATH)
    parser.add_argument("--edge-probs", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
        num_truthful_agents=args.num_truthful_agents,
        num_adversarial_agents=args.num_adversarial_agents,
    )

    if args.mode == "random_connected":
        result = asyncio.run(
            evaluate_random_baseline(
                swarm=swarm,
                dataset=dataset,
                edge_probability=args.random_edge_prob,
                num_trials=args.random_trials,
                seed=args.seed,
                verbose=args.verbose,
            )
        )
        print(f"Mode: {args.mode}")
        print(f"Mean accuracy: {result['mean_accuracy']:.3f}")
        for trial in result["trials"]:
            print(
                f"  trial={trial['trial']} accuracy={trial['accuracy']:.3f} "
                f"sampled_edges={trial['sampled_edges']}"
            )
    else:
        explicit_edge_probs = parse_edge_probs(args.edge_probs)
        if explicit_edge_probs is not None:
            edge_probs = explicit_edge_probs
        else:
            artifact = load_artifact(args.artifact_path)
            edge_probs = artifact.edge_probs

        result = asyncio.run(
            evaluate_dataset(
                swarm=swarm,
                dataset=dataset,
                threshold=args.threshold,
                edge_probs=edge_probs,
                verbose=args.verbose,
            )
        )
        print(f"Mode: {args.mode}")
        print(f"Accuracy: {result['accuracy']:.3f}")
        print(f"Edge mask: {result['edge_mask']}")
        print(f"Edge probs: {[round(prob, 4) for prob in result['edge_probs']]}")


if __name__ == "__main__":
    main()
