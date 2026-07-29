"""Home-win-rate baseline bound to an exact ordered row set."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256

from .metrics import EPSILON, clip_probability


def _digest_lines(values: Sequence[object]) -> str:
    """Hash the canonical JSON list used by model row-set receipts."""
    payload = json.dumps(
        list(values),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class RowSetReceipt:
    """Identity receipt shared by final preprocessing, model, and baseline."""

    row_ids: tuple[int, ...]
    row_count: int
    rowset_sha256: str
    label_sha256: str

    @classmethod
    def from_rows(cls, row_ids: Iterable[int], labels: Iterable[int | bool]) -> RowSetReceipt:
        ids = tuple(int(row_id) for row_id in row_ids)
        ys = tuple(int(label) for label in labels)
        if not ids:
            raise ValueError("row set must not be empty")
        if len(ids) != len(ys):
            raise ValueError("row IDs and labels must have equal lengths")
        if len(ids) != len(set(ids)):
            raise ValueError("row IDs must be unique")
        if any(label not in (0, 1) for label in ys):
            raise ValueError("labels must be binary")
        return cls(
            row_ids=ids,
            row_count=len(ids),
            rowset_sha256=_digest_lines(ids),
            label_sha256=_digest_lines(ys),
        )

    def assert_identical(self, other: RowSetReceipt) -> None:
        if self != other:
            raise ValueError("row set receipt is not byte-identical")


@dataclass(frozen=True, slots=True)
class HomeWinBaseline:
    """Constant home-win predictor trained on the final refit row set only."""

    probability: float
    receipt: RowSetReceipt

    @classmethod
    def fit(
        cls,
        row_ids: Iterable[int],
        labels: Iterable[int | bool],
        *,
        expected_receipt: RowSetReceipt | None = None,
    ) -> HomeWinBaseline:
        ids = tuple(row_ids)
        ys = tuple(int(label) for label in labels)
        receipt = RowSetReceipt.from_rows(ids, ys)
        if expected_receipt is not None:
            expected_receipt.assert_identical(receipt)
        return cls(probability=sum(ys) / len(ys), receipt=receipt)

    def predict_home_win_probability(self, row_ids: Iterable[int]) -> tuple[float, ...]:
        ids = tuple(int(row_id) for row_id in row_ids)
        if ids != self.receipt.row_ids:
            raise ValueError("baseline predictions require the exact receipt row order")
        return tuple(self.probability for _ in ids)

    def clipped_probability(self, *, epsilon: float = EPSILON) -> float:
        return clip_probability(self.probability, epsilon=epsilon)
