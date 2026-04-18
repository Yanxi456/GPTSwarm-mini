from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mini_swarm.mmlu import ensure_mmlu_root, is_real_mmlu_data_root, resolve_mmlu_root


def default_dataset_root() -> Path:
    candidates = [
        PROJECT_ROOT / "datasets" / "MMLU",
        PROJECT_ROOT.parent / "GPTSwarm" / "datasets" / "MMLU",
        PROJECT_ROOT.parent / "datasets" / "MMLU",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and prepare the real MMLU dataset.")
    parser.add_argument("--dataset-root", type=Path, default=default_dataset_root())
    parser.add_argument("--force-download", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    before = resolve_mmlu_root(args.dataset_root)
    resolved = ensure_mmlu_root(
        args.dataset_root,
        download=True,
        force_download=args.force_download,
    )
    print(f"Requested dataset root: {args.dataset_root}")
    print(f"Resolved data root: {resolved}")
    print(f"Already present before run: {is_real_mmlu_data_root(before)}")
    print(f"Prepared successfully: {is_real_mmlu_data_root(resolved)}")


if __name__ == "__main__":
    main()
