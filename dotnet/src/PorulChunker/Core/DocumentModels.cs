namespace PorulChunker.Core;

/// <summary>
/// Immutable structural unit within a parsed document.
/// </summary>
public sealed record DocumentBlock
{
    /// <summary>Unique block identifier within the document.</summary>
    public required string BlockId { get; init; }

    /// <summary>Structural role of this block.</summary>
    public required BlockType BlockType { get; init; }

    /// <summary>Textual content of the block.</summary>
    public required string Content { get; init; }

    /// <summary>Optional heading depth (1..6) for heading blocks.</summary>
    public int? Level { get; init; }

    /// <summary>Hierarchical heading breadcrumb active at this block.</summary>
    public IReadOnlyList<string> HeadingPath { get; init; } = Array.Empty<string>();

    /// <summary>Optional 1-based page number for paginated formats.</summary>
    public int? PageNumber { get; init; }

    /// <summary>Optional programming language tag for code blocks.</summary>
    public string? Language { get; init; }

    /// <summary>Inclusive 0-based start character offset in the source text.</summary>
    public int StartChar { get; init; }

    /// <summary>Exclusive 0-based end character offset in the source text.</summary>
    public int EndChar { get; init; }

    /// <summary>Additional parser metadata attached to this block.</summary>
    public IReadOnlyDictionary<string, object?> Metadata { get; init; } =
        new Dictionary<string, object?>();
}

/// <summary>
/// Immutable document intermediate representation produced by <see cref="IDocumentParser"/>.
/// </summary>
public sealed record DocumentIr
{
    /// <summary>Deterministic document identifier.</summary>
    public required string DocId { get; init; }

    /// <summary>Origin label or file path of the document.</summary>
    public required string Source { get; init; }

    /// <summary>Normalized format name (e.g. "markdown").</summary>
    public required string Format { get; init; }

    /// <summary>Ordered sequence of structural blocks.</summary>
    public IReadOnlyList<DocumentBlock> Blocks { get; init; } = Array.Empty<DocumentBlock>();

    /// <summary>True if the document contains one or more image blocks.</summary>
    public bool HasImages { get; init; }

    /// <summary>Document-level metadata.</summary>
    public IReadOnlyDictionary<string, object?> Metadata { get; init; } =
        new Dictionary<string, object?>();
}

/// <summary>
/// Immutable final chunk output produced by <see cref="ChunkPlanner"/>.
/// </summary>
public sealed record PorulChunk
{
    /// <summary>Unique deterministic chunk identifier.</summary>
    public required string ChunkId { get; init; }

    /// <summary>Parent document identifier.</summary>
    public required string DocumentId { get; init; }

    /// <summary>0-based sequential chunk index within the document.</summary>
    public required int Index { get; init; }

    /// <summary>Clean raw content for display and citation.</summary>
    public required string RawContent { get; init; }

    /// <summary>Context-enriched text (with optional section breadcrumb) for embedding.</summary>
    public required string EmbedText { get; init; }

    /// <summary>Representative heading hierarchy active for this chunk.</summary>
    public IReadOnlyList<string> HeadingPath { get; init; } = Array.Empty<string>();

    /// <summary>Primary structural block type represented by this chunk.</summary>
    public required BlockType BlockType { get; init; }

    /// <summary>Token count of <see cref="RawContent"/> under the active token counter.</summary>
    public required int TokenCount { get; init; }

    /// <summary>Start character offset in the original document text.</summary>
    public required int StartChar { get; init; }

    /// <summary>End character offset in the original document text.</summary>
    public required int EndChar { get; init; }

    /// <summary>Provenance and structural flags attached to this chunk.</summary>
    public IReadOnlyDictionary<string, object?> Metadata { get; init; } =
        new Dictionary<string, object?>();
}

/// <summary>
/// Validated configuration governing chunk sizing, boundaries, and structural rules.
/// </summary>
public sealed record ChunkingConfig
{
    /// <summary>Minimum target token count for merging small adjacent chunks (default: 64).</summary>
    public int MinTokens { get; init; } = 64;

    /// <summary>Maximum token budget for normal prose and split table chunks (default: 512).</summary>
    public int MaxTokens { get; init; } = 512;

    /// <summary>Token overlap when splitting oversized prose blocks (default: 0).</summary>
    public int OverlapTokens { get; init; } = 0;

    /// <summary>Boundary probability threshold in [0.0, 1.0] (default: 0.55).</summary>
    public double BoundaryThreshold { get; init; } = 0.55;

    /// <summary>Whether to prepend [Section: H1 / H2] breadcrumbs to EmbedText (default: true).</summary>
    public bool IncludeHeadingContext { get; init; } = true;

    /// <summary>Whether fenced code blocks are never split mid-content (default: true).</summary>
    public bool PreserveCodeBlocksAtomically { get; init; } = true;

    /// <summary>Whether oversized Markdown tables repeat headers on every sub-chunk (default: true).</summary>
    public bool RepeatTableHeaders { get; init; } = true;

    /// <summary>
    /// Validates all numeric bounds and cross-field constraints.
    /// </summary>
    public void Validate()
    {
        if (MinTokens < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(MinTokens), "MinTokens must be >= 1.");
        }
        if (MaxTokens <= MinTokens)
        {
            throw new ArgumentException("MinTokens must be strictly less than MaxTokens.");
        }
        if (OverlapTokens < 0 || OverlapTokens >= MaxTokens)
        {
            throw new ArgumentOutOfRangeException(
                nameof(OverlapTokens),
                "OverlapTokens must satisfy 0 <= OverlapTokens < MaxTokens.");
        }
        if (BoundaryThreshold < 0.0 || BoundaryThreshold > 1.0 || double.IsNaN(BoundaryThreshold))
        {
            throw new ArgumentOutOfRangeException(
                nameof(BoundaryThreshold),
                "BoundaryThreshold must be within [0.0, 1.0].");
        }
    }
}
