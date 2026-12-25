"""Pure-Python sliding-window packing and logit reconstruction for ONNX inference.

Mirrors ``training/windowing.py`` exactly so inference tokenization, head+tail unit
truncation, overlap context windows, and probability reconstruction match training.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

IGNORE_INDEX = -100
DEFAULT_MAX_SEQ_LEN = 512
DEFAULT_LEFT_CONTEXT_UNITS = 2
DEFAULT_RIGHT_CONTEXT_UNITS = 2
DEFAULT_MAX_UNIT_TOKENS = 96
DEFAULT_CLS_TOKEN_ID = 101
DEFAULT_SEP_TOKEN_ID = 102
DEFAULT_PAD_TOKEN_ID = 0
DEFAULT_UNK_TOKEN_ID = 100

TokenizeFn = Callable[[str], Sequence[int]]


@dataclass(frozen=True)
class PackedInferenceWindow:
    """One tokenized sliding window ready for ONNX token-classification inference."""

    window_index: int
    input_ids: list[int]
    attention_mask: list[int]
    target_unit_indices: tuple[int, ...]
    target_token_positions: tuple[tuple[int, int], ...]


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


def pack_inference_windows(
    texts: Sequence[str],
    tokenize_fn: TokenizeFn,
    *,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    left_context_units: int = DEFAULT_LEFT_CONTEXT_UNITS,
    right_context_units: int = DEFAULT_RIGHT_CONTEXT_UNITS,
    max_unit_tokens: int = DEFAULT_MAX_UNIT_TOKENS,
    cls_token_id: int = DEFAULT_CLS_TOKEN_ID,
    sep_token_id: int = DEFAULT_SEP_TOKEN_ID,
    unk_token_id: int = DEFAULT_UNK_TOKEN_ID,
) -> list[PackedInferenceWindow]:
    """Pack block texts into overlapping sliding windows matching training layout."""
    if not texts:
        return []
    if max_seq_len < 3:
        raise ValueError(f"max_seq_len must be >= 3, got {max_seq_len}.")
    if left_context_units < 0 or right_context_units < 0:
        raise ValueError("Context unit counts must be non-negative.")

    max_body_tokens = max_seq_len - 2
    effective_unit_cap = min(max_unit_tokens, max_body_tokens)
    if effective_unit_cap <= 0:
        raise ValueError("max_unit_tokens must be positive.")

    tokenized_units: list[list[int]] = []
    for text in texts:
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

    windows: list[PackedInferenceWindow] = []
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
        target_positions: list[tuple[int, int]] = []

        for unit_idx in range(left_start, right_end):
            toks = tokenized_units[unit_idx]
            start_pos = len(input_ids)
            input_ids.extend(toks)
            if target_start <= unit_idx < target_end:
                target_positions.append((unit_idx, start_pos))

        input_ids.append(sep_token_id)
        attention_mask = [1] * len(input_ids)

        windows.append(
            PackedInferenceWindow(
                window_index=len(windows),
                input_ids=input_ids,
                attention_mask=attention_mask,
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
    prob = exp1 / (exp0 + exp1)
    return max(0.0, min(1.0, prob))


def reconstruct_unit_probabilities(
    num_units: int,
    windows: Sequence[PackedInferenceWindow],
    window_logits: Sequence[Sequence[Sequence[float]]],
) -> list[float]:
    """Map window token logits back to one boundary probability per document block."""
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


def pad_window_batch(
    windows: Sequence[PackedInferenceWindow],
    *,
    pad_token_id: int = DEFAULT_PAD_TOKEN_ID,
) -> tuple[list[list[int]], list[list[int]]]:
    """Dynamically pad a batch of windows only to the batch's longest sequence.

    Single-window batches and short batches never pad up to ``max_seq_len=512``.
    """
    if not windows:
        return [], []

    max_len = max(len(window.input_ids) for window in windows)
    batch_input_ids: list[list[int]] = []
    batch_attention_mask: list[list[int]] = []

    for window in windows:
        pad_len = max_len - len(window.input_ids)
        if pad_len == 0:
            batch_input_ids.append(list(window.input_ids))
            batch_attention_mask.append(list(window.attention_mask))
        else:
            batch_input_ids.append([*window.input_ids, *([pad_token_id] * pad_len)])
            batch_attention_mask.append([*window.attention_mask, *([0] * pad_len)])

    return batch_input_ids, batch_attention_mask
