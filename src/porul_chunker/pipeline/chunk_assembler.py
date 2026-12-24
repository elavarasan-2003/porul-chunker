"""Structure-aware chunk assembly, sizing guards, and context enrichment."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from porul_chunker.core.config import ChunkerConfig
from porul_chunker.core.exceptions import BoundaryDetectionError
from porul_chunker.core.models import Block, BlockType, ChunkMetadata, DocumentIR, PorulChunk
from porul_chunker.core.ports import BoundaryDetectorPort, ImageSummarizerPort, TokenizerPort
from porul_chunker.pipeline.table_splitter import split_markdown_table


@dataclass(frozen=True, slots=True)
class _RenderedBlock:
    block: Block
    text: str
    token_count: int
    is_atomic_code: bool = False
    is_table_split: bool = False


@dataclass(slots=True)
class _ChunkDraft:
    blocks: list[_RenderedBlock]
    text: str
    token_count: int
    is_atomic_code: bool = False
    is_table_split: bool = False

    @property
    def heading_path(self) -> tuple[str, ...]:
        return _resolve_heading_path(self.blocks)

    @property
    def is_heading_only(self) -> bool:
        return all(item.block.block_type == BlockType.HEADING for item in self.blocks)

    @property
    def has_table(self) -> bool:
        return any(item.block.block_type == BlockType.TABLE for item in self.blocks)


def _render_block_text(
    block: Block,
    image_summarizer: ImageSummarizerPort | None,
) -> str:
    """Render a structural IR block into canonical Markdown/text content."""
    content = block.content.strip()
    if block.block_type == BlockType.HEADING:
        if not content:
            return ""
        if block.level is not None and block.level > 0 and not content.lstrip().startswith("#"):
            hashes = "#" * min(block.level, 6)
            return f"{hashes} {content}"
        return content

    if block.block_type == BlockType.CODE:
        raw_code = block.content.rstrip()
        if not raw_code.strip():
            return ""
        if raw_code.lstrip().startswith(("```", "~~~")):
            return raw_code
        lang = block.language.strip() if block.language else ""
        return f"```{lang}\n{raw_code}\n```"

    if block.block_type == BlockType.IMAGE_PLACEHOLDER:
        image_bytes = block.metadata.get("image_bytes")
        if image_summarizer is not None and isinstance(image_bytes, bytes):
            context = " / ".join(block.heading_path) if block.heading_path else content
            summary = image_summarizer.summarize(image_bytes, context=context).strip()
            if summary:
                return f"[Image: {summary}]"
        return content or "[Image]"

    return content


def _resolve_heading_path(items: Sequence[_RenderedBlock]) -> tuple[str, ...]:
    """Select the representative heading breadcrumb path for a chunk."""
    non_empty = [item.block.heading_path for item in items if item.block.heading_path]
    if not non_empty:
        return ()
    first = non_empty[0]
    last = non_empty[-1]
    if last[: len(first)] == first:
        return last
    return first


def _build_draft(
    blocks: list[_RenderedBlock],
    tokenizer: TokenizerPort,
    *,
    is_atomic_code: bool = False,
    is_table_split: bool = False,
) -> _ChunkDraft:
    text = "\n\n".join(item.text for item in blocks)
    token_count = blocks[0].token_count if len(blocks) == 1 else tokenizer.count_tokens(text)
    return _ChunkDraft(
        blocks=blocks,
        text=text,
        token_count=token_count,
        is_atomic_code=is_atomic_code,
        is_table_split=is_table_split,
    )


def _determine_chunk_type(items: Sequence[_RenderedBlock]) -> str:
    non_heading = {
        item.block.block_type for item in items if item.block.block_type != BlockType.HEADING
    }
    if len(non_heading) == 1:
        return next(iter(non_heading)).value
    if not non_heading:
        return BlockType.HEADING.value
    return "mixed"


def _can_merge_drafts(
    left: _ChunkDraft,
    right: _ChunkDraft,
    config: ChunkerConfig,
    tokenizer: TokenizerPort,
) -> bool:
    if left.is_table_split or right.is_table_split:
        return False
    if (left.is_atomic_code and left.token_count > config.max_tokens) or (
        right.is_atomic_code and right.token_count > config.max_tokens
    ):
        return False

    left_hp = left.heading_path
    right_hp = right.heading_path
    same_section = left_hp == right_hp
    heading_leads_into_child = left.is_heading_only and (
        not left_hp or right_hp[: len(left_hp)] == left_hp
    )
    if not (same_section or heading_leads_into_child):
        return False

    merged_text = f"{left.text}\n\n{right.text}"
    return tokenizer.count_tokens(merged_text) <= config.max_tokens


class ChunkAssembler:
    """Groups ``DocumentIR`` blocks into bounded, context-enriched ``PorulChunk``s."""

    def __init__(
        self,
        config: ChunkerConfig,
        detector: BoundaryDetectorPort,
        tokenizer: TokenizerPort,
        image_summarizer: ImageSummarizerPort | None = None,
    ) -> None:
        self._config = config
        self._detector = detector
        self._tokenizer = tokenizer
        self._image_summarizer = image_summarizer

    def assemble(self, doc: DocumentIR) -> list[PorulChunk]:
        """Assemble ``doc`` into an ordered list of immutable ``PorulChunk`` objects."""
        if not doc.blocks:
            return []

        probabilities = self._predict_validated_boundaries(doc.blocks)
        rendered_items, item_probs = self._prepare_rendered_blocks(doc.blocks, probabilities)
        if not rendered_items:
            return []

        drafts = self._group_blocks(rendered_items, item_probs)
        merged_drafts = self._merge_tiny_drafts(drafts)
        guarded_drafts = self._enforce_max_tokens_guard(merged_drafts)
        return self._finalize_chunks(doc, guarded_drafts)

    def _predict_validated_boundaries(self, blocks: Sequence[Block]) -> list[float]:
        probabilities = self._detector.predict_boundaries(blocks)
        if len(probabilities) != len(blocks):
            raise BoundaryDetectionError(
                f"Boundary detector returned {len(probabilities)} probabilities "
                f"for {len(blocks)} blocks."
            )
        for idx, prob in enumerate(probabilities):
            if not (0.0 <= prob <= 1.0):
                raise BoundaryDetectionError(
                    f"Boundary probability at index {idx} must be in [0.0, 1.0], got {prob}."
                )
        return probabilities

    def _prepare_rendered_blocks(
        self,
        blocks: Sequence[Block],
        probabilities: Sequence[float],
    ) -> tuple[list[_RenderedBlock], list[float]]:
        rendered: list[_RenderedBlock] = []
        aligned_probs: list[float] = []
        carried_prob = 0.0

        for idx, block in enumerate(blocks):
            prob = probabilities[idx]
            text = _render_block_text(block, self._image_summarizer)
            if not text:
                if rendered:
                    carried_prob = max(carried_prob, prob)
                continue

            effective_prob = 0.0 if not rendered else max(prob, carried_prob)
            carried_prob = 0.0
            token_count = self._tokenizer.count_tokens(text)
            is_atomic_code = (
                block.block_type == BlockType.CODE and self._config.preserve_code_blocks
            )
            rendered.append(
                _RenderedBlock(
                    block=block,
                    text=text,
                    token_count=token_count,
                    is_atomic_code=is_atomic_code,
                )
            )
            aligned_probs.append(effective_prob)

        return rendered, aligned_probs

    def _group_blocks(
        self,
        items: Sequence[_RenderedBlock],
        probs: Sequence[float],
    ) -> list[_ChunkDraft]:
        drafts: list[_ChunkDraft] = []
        active: list[_RenderedBlock] = []

        def flush_active() -> None:
            if active:
                drafts.append(
                    _build_draft(
                        list(active),
                        self._tokenizer,
                        is_atomic_code=(len(active) == 1 and active[0].is_atomic_code),
                    )
                )
                active.clear()

        for idx, item in enumerate(items):
            prob = probs[idx]

            if item.is_atomic_code and item.token_count > self._config.max_tokens:
                flush_active()
                drafts.append(_build_draft([item], self._tokenizer, is_atomic_code=True))
                continue

            if (
                item.block.block_type == BlockType.TABLE
                and self._config.preserve_tables
                and item.token_count > self._config.max_tokens
            ):
                flush_active()
                parts = split_markdown_table(
                    item.text,
                    self._config.max_tokens,
                    self._tokenizer,
                )
                for part in parts:
                    part_item = _RenderedBlock(
                        block=item.block,
                        text=part,
                        token_count=self._tokenizer.count_tokens(part),
                        is_atomic_code=False,
                        is_table_split=True,
                    )
                    drafts.append(
                        _build_draft([part_item], self._tokenizer, is_table_split=True)
                    )
                continue

            if item.token_count > self._config.max_tokens:
                flush_active()
                slices = self._tokenizer.split_by_tokens(
                    item.text,
                    self._config.max_tokens,
                    self._config.overlap_tokens,
                )
                for piece in slices:
                    piece_item = _RenderedBlock(
                        block=item.block,
                        text=piece,
                        token_count=self._tokenizer.count_tokens(piece),
                    )
                    drafts.append(_build_draft([piece_item], self._tokenizer))
                continue

            if active:
                hit_boundary = prob >= self._config.boundary_threshold
                candidate_text = "\n\n".join([*(b.text for b in active), item.text])
                exceeds_max = (
                    self._tokenizer.count_tokens(candidate_text) > self._config.max_tokens
                )
                if hit_boundary or exceeds_max:
                    flush_active()

            active.append(item)

        flush_active()
        return drafts

    def _merge_tiny_drafts(self, drafts: list[_ChunkDraft]) -> list[_ChunkDraft]:
        if len(drafts) <= 1:
            return drafts

        merged: list[_ChunkDraft] = []
        for curr in drafts:
            if merged and (
                merged[-1].token_count < self._config.min_tokens
                or curr.token_count < self._config.min_tokens
            ) and _can_merge_drafts(merged[-1], curr, self._config, self._tokenizer):
                prev = merged.pop()
                combined_blocks = [*prev.blocks, *curr.blocks]
                merged.append(_build_draft(combined_blocks, self._tokenizer))
                continue
            merged.append(curr)

        return merged

    def _enforce_max_tokens_guard(self, drafts: list[_ChunkDraft]) -> list[_ChunkDraft]:
        guarded: list[_ChunkDraft] = []
        for draft in drafts:
            if draft.is_atomic_code or draft.is_table_split:
                guarded.append(draft)
                continue
            if draft.has_table and self._config.preserve_tables and (
                draft.token_count <= self._config.max_tokens
            ):
                guarded.append(draft)
                continue
            if draft.token_count <= self._config.max_tokens:
                guarded.append(draft)
                continue

            slices = self._tokenizer.split_by_tokens(
                draft.text,
                self._config.max_tokens,
                self._config.overlap_tokens,
            )
            anchor_block = draft.blocks[0].block
            for piece in slices:
                piece_item = _RenderedBlock(
                    block=anchor_block,
                    text=piece,
                    token_count=self._tokenizer.count_tokens(piece),
                )
                guarded.append(_build_draft([piece_item], self._tokenizer))

        return guarded

    def _finalize_chunks(
        self,
        doc: DocumentIR,
        drafts: Sequence[_ChunkDraft],
    ) -> list[PorulChunk]:
        chunks: list[PorulChunk] = []
        for idx, draft in enumerate(drafts):
            raw_content = draft.text
            heading_path = draft.heading_path
            if self._config.include_heading_context and heading_path:
                breadcrumb = f"[Section: {' / '.join(heading_path)}]"
                embed_text = f"{breadcrumb}\n\n{raw_content}"
            else:
                embed_text = raw_content

            page_numbers = tuple(
                sorted(
                    {
                        item.block.page_number
                        for item in draft.blocks
                        if item.block.page_number is not None
                    }
                )
            )
            metadata = ChunkMetadata(
                source=doc.source,
                page_numbers=page_numbers,
                heading_path=heading_path,
                has_table=any(
                    item.block.block_type == BlockType.TABLE for item in draft.blocks
                ),
                has_code=any(
                    item.block.block_type == BlockType.CODE for item in draft.blocks
                ),
                has_images=any(
                    item.block.block_type == BlockType.IMAGE_PLACEHOLDER
                    for item in draft.blocks
                ),
                extra={
                    "doc_id": doc.doc_id,
                    "format": doc.format,
                    "chunk_index": idx,
                },
            )
            chunks.append(
                PorulChunk(
                    chunk_id=f"{doc.doc_id}-chunk-{idx:04d}",
                    embed_text=embed_text,
                    raw_content=raw_content,
                    chunk_type=_determine_chunk_type(draft.blocks),
                    token_count=draft.token_count,
                    metadata=metadata,
                )
            )

        return chunks
