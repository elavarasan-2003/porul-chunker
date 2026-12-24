"""Phase 1 rule-based baseline implementation of ``BoundaryDetectorPort``."""

from __future__ import annotations

from collections.abc import Sequence

from porul_chunker.core.exceptions import BoundaryDetectionError
from porul_chunker.core.models import Block, BlockType


def _validate_probability(name: str, value: float) -> float:
    if not (0.0 <= value <= 1.0):
        raise BoundaryDetectionError(
            f"{name} must be within [0.0, 1.0], got {value}."
        )
    return float(value)


class HeuristicBoundaryDetector:
    """Structural heuristic ``BoundaryDetectorPort`` for Phase 1 chunking.

    Emits boundary probabilities in ``[0.0, 1.0]`` aligned with ``blocks``:
    - Index ``0`` is always ``0.0``.
    - Heading blocks receive high split probability so new sections start cleanly.
    - Blocks immediately following a heading receive ``0.0`` so headings stay attached
      to their body content.
    - Changes in ``heading_path`` without an explicit heading block still signal a
      strong section shift.
    """

    def __init__(
        self,
        *,
        heading_score: float = 1.0,
        section_shift_score: float = 0.9,
        block_transition_score: float = 0.25,
        continuation_score: float = 0.1,
    ) -> None:
        self._heading_score = _validate_probability("heading_score", heading_score)
        self._section_shift_score = _validate_probability(
            "section_shift_score", section_shift_score
        )
        self._block_transition_score = _validate_probability(
            "block_transition_score", block_transition_score
        )
        self._continuation_score = _validate_probability(
            "continuation_score", continuation_score
        )

    def predict_boundaries(self, blocks: Sequence[Block]) -> list[float]:
        """Return boundary probabilities in ``[0.0, 1.0]`` aligned with ``blocks``."""
        if not blocks:
            return []

        probabilities: list[float] = [0.0]
        for idx in range(1, len(blocks)):
            prev_block = blocks[idx - 1]
            curr_block = blocks[idx]

            if curr_block.block_type == BlockType.HEADING:
                score = self._heading_score
            elif prev_block.block_type == BlockType.HEADING:
                score = 0.0
            elif curr_block.heading_path != prev_block.heading_path:
                score = self._section_shift_score
            elif prev_block.block_type in (BlockType.CODE, BlockType.TABLE) or (
                curr_block.block_type in (BlockType.CODE, BlockType.TABLE)
            ):
                score = self._block_transition_score
            else:
                score = self._continuation_score

            probabilities.append(min(1.0, max(0.0, score)))

        return probabilities
