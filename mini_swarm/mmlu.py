from __future__ import annotations

import csv
import random
import re
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence


Record = Dict[str, str]
EXPECTED_FIELDS = ["question", "A", "B", "C", "D", "correct_answer"]
MMLU_TAR_URL = "https://people.eecs.berkeley.edu/~hendrycks/data.tar"
REAL_SPLITS = ("dev", "val", "test")


def normalize_answer(answer: object) -> str:
    text = "" if answer is None else str(answer).strip().upper()
    match = re.search(r"\b([ABCD])\b", text)
    if match:
        return match.group(1)
    if len(text) == 1 and text in {"A", "B", "C", "D"}:
        return text
    return ""


def record_to_prompt(record: Record) -> str:
    return (
        f"{record['question']}\n"
        f"Option A: {record['A']}\n"
        f"Option B: {record['B']}\n"
        f"Option C: {record['C']}\n"
        f"Option D: {record['D']}"
    )


def is_real_mmlu_data_root(path: Path) -> bool:
    if not path.is_dir():
        return False
    return all((path / split).is_dir() for split in REAL_SPLITS)


def resolve_mmlu_root(root_dir: Path) -> Path:
    root_dir = Path(root_dir)
    if root_dir.is_file():
        return root_dir
    if is_real_mmlu_data_root(root_dir):
        return root_dir
    nested_data_dir = root_dir / "data"
    if is_real_mmlu_data_root(nested_data_dir):
        return nested_data_dir
    return root_dir


def download_real_mmlu(
    dataset_root: Path,
    tar_url: str = MMLU_TAR_URL,
    force_download: bool = False,
) -> Path:
    dataset_root = Path(dataset_root)
    data_root = dataset_root / "data"
    tar_path = dataset_root / "data.tar"

    if is_real_mmlu_data_root(data_root):
        return data_root

    dataset_root.mkdir(parents=True, exist_ok=True)
    if force_download or not tar_path.exists():
        urllib.request.urlretrieve(tar_url, tar_path)

    with tarfile.open(tar_path) as archive:
        archive.extractall(dataset_root)

    if not is_real_mmlu_data_root(data_root):
        raise FileNotFoundError(
            f"Downloaded archive but did not produce expected MMLU splits under {data_root}"
        )
    return data_root


def ensure_mmlu_root(
    root_dir: Path,
    download: bool = False,
    force_download: bool = False,
) -> Path:
    resolved = resolve_mmlu_root(root_dir)
    if resolved.is_file() or is_real_mmlu_data_root(resolved):
        return resolved

    nested_dataset_dir = Path(root_dir)
    if nested_dataset_dir.name == "data":
        nested_dataset_dir = nested_dataset_dir.parent
    if download:
        return download_real_mmlu(
            dataset_root=nested_dataset_dir,
            force_download=force_download,
        )
    return resolved


class MMLUDataset:
    def __init__(
        self,
        root_dir: Path,
        split: str,
        limit: Optional[int] = None,
        shuffle_seed: Optional[int] = None,
        auto_download: bool = False,
        force_download: bool = False,
    ) -> None:
        self.root_dir = ensure_mmlu_root(
            Path(root_dir),
            download=auto_download,
            force_download=force_download,
        )
        self.split = split
        self.limit = limit
        self.shuffle_seed = shuffle_seed
        self.records = self._load_records()

    @property
    def split_dir(self) -> Path:
        return self.root_dir / self.split

    def _load_records(self) -> List[Record]:
        csv_paths: List[Path]
        if self.root_dir.is_file():
            csv_paths = [self.root_dir]
        else:
            csv_paths = sorted(self.split_dir.glob("*.csv"))
        if not csv_paths:
            raise FileNotFoundError(f"No CSV files found under {self.split_dir}")

        records: List[Record] = []
        for csv_path in csv_paths:
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                for row in reader:
                    if not row:
                        continue
                    if len(row) != len(EXPECTED_FIELDS):
                        raise ValueError(
                            f"Expected {len(EXPECTED_FIELDS)} columns in {csv_path}, got {len(row)}"
                        )
                    records.append({field: value for field, value in zip(EXPECTED_FIELDS, row)})

        if self.shuffle_seed is not None:
            rng = random.Random(self.shuffle_seed)
            rng.shuffle(records)

        if self.limit is not None:
            records = records[: self.limit]
        return records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Record:
        return self.records[index]

    def iter_records(self) -> Sequence[Record]:
        return self.records
