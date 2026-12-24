"""Validated immutable configuration contract for the chunking pipeline."""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ChunkerConfig(BaseModel):
    """Strict, immutable configuration governing chunk sizing and boundary behavior."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_tokens: int = Field(default=64, ge=1)
    max_tokens: int = Field(default=512, ge=1)
    target_tokens: int | None = Field(default=None, ge=1)
    overlap_tokens: int = Field(default=0, ge=0)
    boundary_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    include_heading_context: bool = True
    preserve_tables: bool = True
    preserve_code_blocks: bool = True
    tokenizer_name: str = Field(default="cl100k_base", min_length=1)

    @model_validator(mode="after")
    def _validate_token_constraints(self) -> Self:
        if self.min_tokens >= self.max_tokens:
            raise ValueError(
                f"min_tokens ({self.min_tokens}) must be strictly less than "
                f"max_tokens ({self.max_tokens})."
            )
        if self.overlap_tokens >= self.max_tokens:
            raise ValueError(
                f"overlap_tokens ({self.overlap_tokens}) must be strictly less than "
                f"max_tokens ({self.max_tokens})."
            )
        if self.target_tokens is not None and not (
            self.min_tokens <= self.target_tokens <= self.max_tokens
        ):
            raise ValueError(
                f"target_tokens ({self.target_tokens}) must lie within "
                f"[{self.min_tokens}, {self.max_tokens}]."
            )
        return self
