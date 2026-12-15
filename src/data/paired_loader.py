"""PyTorch Dataset and DataLoader helpers for paired (CC, MLO) mammograms."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _worker_init_fn(worker_id: int) -> None:
    """Assign distinct NumPy RNG seeds across DataLoader workers (supports Subset wrappers)."""
    w_info = torch.utils.data.get_worker_info()
    if w_info is not None:
        ds = w_info.dataset
        while hasattr(ds, "dataset"):
            ds = ds.dataset
        mapper = getattr(ds, "mapper", None)
        if mapper is not None and hasattr(mapper, "_rng"):
            base_seed = int(w_info.seed % (2**31))
            mapper._rng = np.random.default_rng(base_seed + int(worker_id))


class PairedMammogramDataset(Dataset):
    """Dataset iterating over paired ipsilateral (CC, MLO) JSON records."""

    def __init__(self, pairs_json_path: str | Path, mapper: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None):
        data = json.loads(Path(pairs_json_path).read_text(encoding="utf-8"))
        self.pairs: List[Dict[str, Any]] = data.get("pairs", [])
        self.stats: Dict[str, Any] = data.get("stats", {})
        self.categories: List[Dict[str, Any]] = data.get("categories", [{"id": 1, "name": "Mass"}])
        self.mapper = mapper

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.pairs[idx]
        return self.mapper(rec) if self.mapper is not None else rec


def paired_collate_fn(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Preserve variable-resolution pair dictionaries per Detectron2 convention."""
    return batch


def build_paired_dataloader(
    pairs_json_path: str | Path,
    mapper: Callable[[Dict[str, Any]], Dict[str, Any]],
    batch_size: int = 1,
    shuffle: bool = False,
    num_workers: int = 2,
) -> DataLoader:
    """Create a DataLoader yielding paired CC/MLO batches."""
    ds = PairedMammogramDataset(pairs_json_path=pairs_json_path, mapper=mapper)
    return DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        collate_fn=paired_collate_fn,
        worker_init_fn=_worker_init_fn if int(num_workers) > 0 else None,
        pin_memory=False,
    )
