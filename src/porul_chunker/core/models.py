"""Immutable domain Intermediate Representation (IR) and chunk output contracts."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class BlockType(StrEnum):
    """Structural block types extracted into the Document Intermediate Representation."""

    HEADING = "heading"
    PARAGRAPH = "paragraph"
    CODE = "code"
    TABLE = "table"
    LIST = "list"
    IMAGE_PLACEHOLDER = "image_placeholder"


class Block(BaseModel):
    """Immutable structural unit within a parsed document."""

    model_config = ConfigDict(frozen=True)

    block_id: str
    block_type: BlockType
    content: str
    level: int | None = None
    heading_path: tuple[str, ...] = ()
    page_number: int | None = None
    language: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentIR(BaseModel):
    """Immutable Intermediate Representation produced by document parser adapters."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    source: str
    format: str
    blocks: tuple[Block, ...] = ()
    has_images: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChunkMetadata(BaseModel):
    """Immutable provenance and structural metadata attached to each output chunk."""

    model_config = ConfigDict(frozen=True)

    source: str
    page_numbers: tuple[int, ...] = ()
    heading_path: tuple[str, ...] = ()
    has_table: bool = False
    has_code: bool = False
    has_images: bool = False
    extra: dict[str, Any] = Field(default_factory=dict)


class PorulChunk(BaseModel):
    """Immutable final chunk contract produced by the chunking pipeline."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    embed_text: str
    raw_content: str
    chunk_type: str
    token_count: int = Field(ge=0)
    metadata: ChunkMetadata
