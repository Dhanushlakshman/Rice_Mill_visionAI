"""Deterministic group-aware dataset splitting.

Every item from the same group is assigned to one split. For OCR, the source
image is the group, so multiple plate crops from one photograph cannot leak
across train, validation, and test sets.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Mapping, Sequence


@dataclass(frozen=True)
class SplitRatios:
    train: float = 0.70
    val: float = 0.15
    test: float = 0.15

    def as_dict(self) -> dict[str, float]:
        values = {"train": self.train, "val": self.val, "test": self.test}
        if any(value <= 0 for value in values.values()):
            raise ValueError("All split ratios must be positive")
        if abs(sum(values.values()) - 1.0) > 1e-9:
            raise ValueError("Split ratios must sum to 1.0")
        return values


def assign_grouped_splits(
    group_weights: Mapping[str, int],
    ratios: SplitRatios,
    seed: int = 42,
) -> dict[str, str]:
    """Assign whole groups while approximately balancing item counts."""
    ratio_values = ratios.as_dict()
    if not group_weights:
        return {}
    if any(weight <= 0 for weight in group_weights.values()):
        raise ValueError("Group weights must be positive integers")
    if len(group_weights) < len(ratio_values):
        raise ValueError("At least three groups are required for train/val/test splitting")

    total = sum(group_weights.values())
    targets = {name: total * ratio for name, ratio in ratio_values.items()}
    current = {name: 0 for name in ratio_values}
    split_order = tuple(ratio_values)

    def stable_key(group: str) -> str:
        return sha256(f"{seed}:{group}".encode("utf-8")).hexdigest()

    ordered_groups = sorted(group_weights, key=lambda group: (-group_weights[group], stable_key(group)))
    assignments: dict[str, str] = {}
    for index, group in enumerate(ordered_groups):
        groups_left = len(ordered_groups) - index
        empty_splits = [name for name in split_order if name not in assignments.values()]
        if groups_left == len(empty_splits):
            chosen = empty_splits[0]
        else:
            chosen = max(
                split_order,
                key=lambda name: (targets[name] - current[name], -split_order.index(name)),
            )
        assignments[group] = chosen
        current[chosen] += group_weights[group]
    return assignments


def assert_no_group_leakage(rows: Sequence[Mapping[str, str]]) -> None:
    """Raise if one group occurs in more than one split."""
    seen: dict[str, str] = {}
    for row in rows:
        group = row["group_id"]
        split = row["split"]
        previous = seen.setdefault(group, split)
        if previous != split:
            raise ValueError(f"Group leakage detected for {group!r}: {previous} and {split}")
