from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


class Stage1LatentCacheDataset(Dataset):
    """Dataset over PI0.5 stage1 latent cache shards.

    Each item has the same tensor keys consumed by the stage1 training loop, plus
    a string ``prompt`` field. Floating tensors are restored to float32 so cache
    storage can use float16 without changing training numerics downstream.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        kind: str,
        *,
        max_items: int | None = None,
        shard_cache_size: int = 2,
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.kind = str(kind)
        self.root = self.cache_dir / self.kind
        if self.kind not in {"normal", "failure"}:
            raise ValueError(f"Unsupported cache kind: {self.kind}")
        if not self.root.exists():
            raise FileNotFoundError(f"Cache kind directory not found: {self.root}")

        self.shards = sorted(self.root.glob("rank*/shard_*.pt"))
        if not self.shards:
            raise FileNotFoundError(f"No cache shards found under {self.root}")

        self.index: list[tuple[int, int]] = []
        for shard_idx, path in enumerate(self.shards):
            payload = torch.load(path, map_location="cpu")
            tensors = payload.get("tensors", {})
            if not tensors:
                continue
            first = next(iter(tensors.values()))
            n = int(first.shape[0]) if isinstance(first, torch.Tensor) and first.ndim > 0 else 0
            for item_idx in range(n):
                self.index.append((shard_idx, item_idx))
                if max_items is not None and len(self.index) >= int(max_items):
                    break
            if max_items is not None and len(self.index) >= int(max_items):
                break

        if not self.index:
            raise RuntimeError(f"No cached samples found under {self.root}")
        self.shard_cache_size = max(1, int(shard_cache_size))
        self._payload_cache: OrderedDict[int, dict[str, Any]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.index)

    def _load_payload(self, shard_idx: int) -> dict[str, Any]:
        cached = self._payload_cache.get(shard_idx)
        if cached is not None:
            self._payload_cache.move_to_end(shard_idx)
            return cached
        payload = torch.load(self.shards[shard_idx], map_location="cpu")
        self._payload_cache[shard_idx] = payload
        while len(self._payload_cache) > self.shard_cache_size:
            self._payload_cache.popitem(last=False)
        return payload

    @staticmethod
    def _item_tensor(value: torch.Tensor, item_idx: int) -> torch.Tensor:
        out = value[item_idx]
        if out.is_floating_point():
            out = out.float()
        return out

    def __getitem__(self, idx: int) -> dict[str, Any]:
        shard_idx, item_idx = self.index[int(idx)]
        payload = self._load_payload(shard_idx)
        prompts = payload.get("prompts", [])
        tensors = payload.get("tensors", {})
        item: dict[str, Any] = {
            "prompt": str(prompts[item_idx]) if item_idx < len(prompts) else "",
        }
        for key, value in tensors.items():
            if isinstance(value, torch.Tensor):
                item[key] = self._item_tensor(value, item_idx)
        item["cache_kind"] = self.kind
        item["cache_shard_idx"] = torch.tensor(shard_idx, dtype=torch.long)
        item["cache_item_idx"] = torch.tensor(item_idx, dtype=torch.long)
        return item
