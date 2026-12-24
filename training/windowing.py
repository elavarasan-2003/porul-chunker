"""Sliding-window unit packing, label alignment, and boundary metrics.

Pure-Python module shared between model training and Phase 2 inference.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

IGNORE_INDEX = -100
DEFAULT_MAX_SEQ_LEN = 512
DEFAULT_LEFT_CONTEXT_UNITS = 2
DEFAULT_RIGHT_CONTEXT_UNITS = 2
DEFAULT_MAX_UNIT_TOKENS = 96
DEFAULT_CLS_TOKEN_ID = 101
DEFAULT_SEP_TOKEN_ID = 102
DEFAULT_PAD_TOKEN_ID = 0

TokenizeFn = Callable[[str], Sequence[int]]


@dataclass(frozen=True)
class UnitSample:
    """Single document unit with optional binary boundary label."""

    doc_id: str
    unit_index: int
    text: str
    block_type: str
    label: int = 0


@dataclass(frozen=True)
class PackedWindow:
    """One tokenized sliding window ready for token-classification forward/loss."""

    doc_id: str
    window_index: int
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    target_unit_indices: tuple[int, ...]
    target_token_positions: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class BoundaryMetrics:
    """Binary boundary classification metrics at a given probability threshold."""

    threshold: float
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int
    tn: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSON-friendly dictionary."""
        return {
            "threshold": self.threshold,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
        }


def load_grouped_jsonl(jsonl_path: Path) -> list[list[UnitSample]]:
    """Load a dataset JSONL file and return documents ordered by ``unit_index``."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Dataset JSONL file not found: {jsonl_path}")

    docs: dict[str, list[UnitSample]] = {}
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            sample = UnitSample(
                doc_id=str(row["doc_id"]),
                unit_index=int(row["unit_index"]),
                text=str(row["text"]),
                block_type=str(row["block_type"]),
                label=int(row["label"]),
            )
            docs.setdefault(sample.doc_id, []).append(sample)

    grouped: list[list[UnitSample]] = []
    for doc_id in docs:
        units = sorted(docs[doc_id], key=lambda item: item.unit_index)
        grouped.append(units)
    return grouped


def truncate_unit_tokens(token_ids: Sequence[int], max_unit_tokens: int) -> list[int]:
    """Cap a single unit to ``max_unit_tokens`` via head+tail truncation."""
    if max_unit_tokens <= 0:
        raise ValueError(f"max_unit_tokens must be positive, got {max_unit_tokens}.")
    if len(token_ids) <= max_unit_tokens:
        return list(token_ids)
    if max_unit_tokens == 1:
        return [token_ids[0]]

    head_len = (max_unit_tokens + 1) // 2
    tail_len = max_unit_tokens - head_len
    return [*token_ids[:head_len], *token_ids[len(token_ids) - tail_len :]]


def pack_document_windows(
    units: Sequence[UnitSample | str],
    tokenize_fn: TokenizeFn,
    *,
    doc_id: str = "doc",
    labels: Sequence[int] | None = None,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    left_context_units: int = DEFAULT_LEFT_CONTEXT_UNITS,
    right_context_units: int = DEFAULT_RIGHT_CONTEXT_UNITS,
    max_unit_tokens: int = DEFAULT_MAX_UNIT_TOKENS,
    cls_token_id: int = DEFAULT_CLS_TOKEN_ID,
    sep_token_id: int = DEFAULT_SEP_TOKEN_ID,
    unk_token_id: int = DEFAULT_PAD_TOKEN_ID,
) -> list[PackedWindow]:
    """Pack a document's units into overlapping windows with exact target masking.

    Every unit belongs to exactly one window as a target unit. Unit index ``0`` of the
    document, left/right context overlap units, subword continuations, and ``[CLS]``/
    ``[SEP]`` tokens always receive ``labels == IGNORE_INDEX`` (``-100``).
    """
    if not units:
        return []
    if max_seq_len < 3:
        raise ValueError(f"max_seq_len must be >= 3, got {max_seq_len}.")
    if left_context_units < 0 or right_context_units < 0:
        raise ValueError("Context unit counts must be non-negative.")

    max_body_tokens = max_seq_len - 2
    effective_unit_cap = min(max_unit_tokens, max_body_tokens)
    if effective_unit_cap <= 0:
        raise ValueError("max_unit_tokens must be positive.")

    unit_texts: list[str] = []
    unit_labels: list[int] = []
    resolved_doc_id = doc_id

    for idx, item in enumerate(units):
        if isinstance(item, UnitSample):
            if idx == 0:
                resolved_doc_id = item.doc_id
            unit_texts.append(item.text)
            unit_labels.append(0 if idx == 0 else int(item.label))
        else:
            unit_texts.append(item)
            raw_lbl = int(labels[idx]) if labels is not None else 0
            unit_labels.append(0 if idx == 0 else raw_lbl)

    if labels is not None:
        if len(labels) != len(units):
            raise ValueError(
                f"Length mismatch: got {len(units)} units and {len(labels)} labels."
            )
        unit_labels = [0 if idx == 0 else int(lbl) for idx, lbl in enumerate(labels)]

    tokenized_units: list[list[int]] = []
    for text in unit_texts:
        raw_ids = list(tokenize_fn(text))
        capped = truncate_unit_tokens(raw_ids, effective_unit_cap)
        if not capped:
            capped = [unk_token_id]
        tokenized_units.append(capped)

    num_units = len(tokenized_units)
    prefix_lengths = [0] * (num_units + 1)
    for idx, tok_ids in enumerate(tokenized_units):
        prefix_lengths[idx + 1] = prefix_lengths[idx] + len(tok_ids)

    def span_token_count(start_idx: int, end_idx: int) -> int:
        return prefix_lengths[end_idx] - prefix_lengths[start_idx]

    windows: list[PackedWindow] = []
    target_start = 0

    while target_start < num_units:
        left_start = max(0, target_start - left_context_units)
        while (
            left_start < target_start
            and span_token_count(left_start, target_start + 1) > max_body_tokens
        ):
            left_start += 1

        target_end = target_start + 1
        while target_end < num_units:
            cand_end = target_end + 1
            cand_right_end = min(num_units, cand_end + right_context_units)
            if span_token_count(left_start, cand_right_end) <= max_body_tokens:
                target_end = cand_end
            else:
                break

        right_end = target_end
        max_right = min(num_units, target_end + right_context_units)
        while (
            right_end < max_right
            and span_token_count(left_start, right_end + 1) <= max_body_tokens
        ):
            right_end += 1

        input_ids: list[int] = [cls_token_id]
        window_labels: list[int] = [IGNORE_INDEX]
        target_positions: list[tuple[int, int]] = []

        for unit_idx in range(left_start, right_end):
            toks = tokenized_units[unit_idx]
            start_pos = len(input_ids)
            is_target = target_start <= unit_idx < target_end
            input_ids.extend(toks)

            if is_target:
                target_positions.append((unit_idx, start_pos))
                first_label = IGNORE_INDEX if unit_idx == 0 else unit_labels[unit_idx]
                window_labels.append(first_label)
                window_labels.extend([IGNORE_INDEX] * (len(toks) - 1))
            else:
                window_labels.extend([IGNORE_INDEX] * len(toks))

        input_ids.append(sep_token_id)
        window_labels.append(IGNORE_INDEX)
        attention_mask = [1] * len(input_ids)

        windows.append(
            PackedWindow(
                doc_id=resolved_doc_id,
                window_index=len(windows),
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=window_labels,
                target_unit_indices=tuple(range(target_start, target_end)),
                target_token_positions=tuple(target_positions),
            )
        )
        target_start = target_end

    return windows


def _softmax_prob_positive(logit_pair: Sequence[float]) -> float:
    """Compute numerically stable softmax probability for class 1."""
    if len(logit_pair) < 2:
        raise ValueError(f"Expected 2 class logits, got {len(logit_pair)}.")
    l0 = float(logit_pair[0])
    l1 = float(logit_pair[1])
    max_logit = l0 if l0 >= l1 else l1
    exp0 = math.exp(l0 - max_logit)
    exp1 = math.exp(l1 - max_logit)
    return exp1 / (exp0 + exp1)


def reconstruct_unit_probabilities(
    num_units: int,
    windows: Sequence[PackedWindow],
    window_logits: Sequence[Sequence[Sequence[float]]],
) -> list[float]:
    """Map window token logits back to one boundary probability per document unit."""
    if num_units <= 0:
        return []
    if len(windows) != len(window_logits):
        raise ValueError(
            f"Window count ({len(windows)}) does not match logits count ({len(window_logits)})."
        )

    probs = [0.0] * num_units
    for window, logits in zip(windows, window_logits, strict=True):
        if len(logits) < len(window.input_ids):
            raise ValueError(
                f"Logit sequence length ({len(logits)}) shorter than window "
                f"input_ids ({len(window.input_ids)})."
            )
        for unit_idx, tok_pos in window.target_token_positions:
            if unit_idx == 0:
                probs[0] = 0.0
            else:
                probs[unit_idx] = _softmax_prob_positive(logits[tok_pos])

    probs[0] = 0.0
    return probs


def compute_boundary_metrics(
    y_true: Sequence[int],
    y_probs: Sequence[float],
    threshold: float = 0.5,
) -> BoundaryMetrics:
    """Compute Precision, Recall, Boundary F1, and confusion counts at ``threshold``."""
    if len(y_true) != len(y_probs):
        raise ValueError(
            f"Length mismatch: y_true ({len(y_true)}) vs y_probs ({len(y_probs)})."
        )

    tp = fp = fn = tn = 0
    for truth, prob in zip(y_true, y_probs, strict=True):
        pred = 1 if prob >= threshold else 0
        if truth == 1 and pred == 1:
            tp += 1
        elif truth == 0 and pred == 1:
            fp += 1
        elif truth == 1 and pred == 0:
            fn += 1
        else:
            tn += 1

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )

    return BoundaryMetrics(
        threshold=float(threshold),
        precision=precision,
        recall=recall,
        f1=f1,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
    )


def find_best_threshold(
    y_true: Sequence[int],
    y_probs: Sequence[float],
) -> tuple[float, BoundaryMetrics]:
    """Sweep thresholds ``0.30..0.80`` in ``0.05`` steps and maximize Boundary F1."""
    best_threshold = 0.5
    best_metrics = compute_boundary_metrics(y_true, y_probs, threshold=0.5)

    for step in range(30, 85, 5):
        threshold = round(step / 100.0, 2)
        metrics = compute_boundary_metrics(y_true, y_probs, threshold=threshold)
        if metrics.f1 > best_metrics.f1 or (
            math.isclose(metrics.f1, best_metrics.f1, rel_tol=0.0, abs_tol=1e-12)
            and abs(threshold - 0.5) < abs(best_threshold - 0.5)
        ):
            best_threshold = threshold
            best_metrics = metrics

    return best_threshold, best_metrics
