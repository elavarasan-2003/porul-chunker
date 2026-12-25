using System.Text.RegularExpressions;

namespace PorulChunker.Core;

/// <summary>
/// Structure-aware chunk assembler with Python v0.1.0 parity: hybrid boundary splitting,
/// MinTokens merging, atomic code preservation, table header repetition, sentence-aware
/// oversized prose splitting, and [Section: ...] breadcrumb enrichment.
/// </summary>
public sealed partial class ChunkPlanner
{
    private readonly ChunkingConfig _config;
    private readonly IBoundaryDetector _detector;
    private readonly ITokenCounter _tokenCounter;

    [GeneratedRegex(@"(?<=[.!?])\s+|\n+", RegexOptions.Compiled)]
    private static partial Regex SentenceSplitRegex();

    private sealed record RenderedBlock(
        DocumentBlock Block,
        string Text,
        int TokenCount,
        bool IsAtomicCode = false,
        bool IsTableSplit = false);

    private sealed class ChunkDraft
    {
        public required List<RenderedBlock> Blocks { get; init; }
        public required string Text { get; init; }
        public required int TokenCount { get; init; }
        public bool IsAtomicCode { get; init; }
        public bool IsTableSplit { get; init; }

        public IReadOnlyList<string> HeadingPath => ResolveHeadingPath(Blocks);

        public bool IsHeadingOnly =>
            Blocks.All(static item => item.Block.BlockType == BlockType.Heading);

        public bool HasTable =>
            Blocks.Any(static item => item.Block.BlockType == BlockType.Table);
    }

    /// <summary>
    /// Initialize a new <see cref="ChunkPlanner"/> with validated configuration and ports.
    /// </summary>
    public ChunkPlanner(
        ChunkingConfig config,
        IBoundaryDetector detector,
        ITokenCounter tokenCounter)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(detector);
        ArgumentNullException.ThrowIfNull(tokenCounter);
        config.Validate();

        _config = config;
        _detector = detector;
        _tokenCounter = tokenCounter;
    }

    /// <summary>
    /// Assemble <paramref name="document"/> into bounded, context-enriched <see cref="PorulChunk"/> items.
    /// </summary>
    public IReadOnlyList<PorulChunk> Assemble(DocumentIr document)
    {
        ArgumentNullException.ThrowIfNull(document);
        if (document.Blocks.Count == 0)
        {
            return Array.Empty<PorulChunk>();
        }

        var probabilities = PredictValidatedBoundaries(document.Blocks);
        var (renderedItems, itemProbs) = PrepareRenderedBlocks(document.Blocks, probabilities);
        if (renderedItems.Count == 0)
        {
            return Array.Empty<PorulChunk>();
        }

        var drafts = GroupBlocks(renderedItems, itemProbs);
        var merged = MergeTinyDrafts(drafts);
        var guarded = EnforceMaxTokensGuard(merged);
        return FinalizeChunks(document, guarded);
    }

    private IReadOnlyList<double> PredictValidatedBoundaries(IReadOnlyList<DocumentBlock> blocks)
    {
        var probabilities = _detector.PredictBoundaries(blocks);
        if (probabilities.Count != blocks.Count)
        {
            throw new InvalidOperationException(
                $"Boundary detector returned {probabilities.Count} probabilities for {blocks.Count} blocks.");
        }

        for (var i = 0; i < probabilities.Count; i++)
        {
            var prob = probabilities[i];
            if (double.IsNaN(prob) || prob < 0.0 || prob > 1.0)
            {
                throw new InvalidOperationException(
                    $"Boundary probability at index {i} must be in [0.0, 1.0], got {prob}.");
            }
        }

        return probabilities;
    }

    private (List<RenderedBlock> Items, List<double> Probs) PrepareRenderedBlocks(
        IReadOnlyList<DocumentBlock> blocks,
        IReadOnlyList<double> probabilities)
    {
        var rendered = new List<RenderedBlock>(blocks.Count);
        var alignedProbs = new List<double>(blocks.Count);
        var carriedProb = 0.0;

        for (var i = 0; i < blocks.Count; i++)
        {
            var block = blocks[i];
            var prob = probabilities[i];
            var text = RenderBlockText(block);
            if (string.IsNullOrEmpty(text))
            {
                if (rendered.Count > 0)
                {
                    carriedProb = Math.Max(carriedProb, prob);
                }
                continue;
            }

            var effectiveProb = rendered.Count == 0 ? 0.0 : Math.Max(prob, carriedProb);
            carriedProb = 0.0;
            var tokenCount = _tokenCounter.CountTokens(text);
            var isAtomicCode = block.BlockType == BlockType.Code && _config.PreserveCodeBlocksAtomically;

            rendered.Add(new RenderedBlock(block, text, tokenCount, isAtomicCode));
            alignedProbs.Add(effectiveProb);
        }

        return (rendered, alignedProbs);
    }

    private static string RenderBlockText(DocumentBlock block)
    {
        var content = block.Content.Trim();
        if (block.BlockType == BlockType.Heading)
        {
            if (string.IsNullOrEmpty(content))
            {
                return string.Empty;
            }
            if (block.Level is > 0 && !content.TrimStart().StartsWith('#'))
            {
                var hashes = new string('#', Math.Min(block.Level.Value, 6));
                return $"{hashes} {content}";
            }
            return content;
        }

        if (block.BlockType == BlockType.Code)
        {
            var rawCode = block.Content.TrimEnd();
            if (string.IsNullOrWhiteSpace(rawCode))
            {
                return string.Empty;
            }
            var trimmedStart = rawCode.TrimStart();
            if (trimmedStart.StartsWith("```", StringComparison.Ordinal)
                || trimmedStart.StartsWith("~~~", StringComparison.Ordinal))
            {
                return rawCode;
            }
            var lang = block.Language?.Trim() ?? string.Empty;
            return $"```{lang}\n{rawCode}\n```";
        }

        if (block.BlockType == BlockType.Image)
        {
            return string.IsNullOrEmpty(content) ? "[Image]" : content;
        }

        return content;
    }

    private List<ChunkDraft> GroupBlocks(
        IReadOnlyList<RenderedBlock> items,
        IReadOnlyList<double> probs)
    {
        var drafts = new List<ChunkDraft>();
        var active = new List<RenderedBlock>();

        void FlushActive()
        {
            if (active.Count > 0)
            {
                var copy = active.ToList();
                var isAtomic = copy.Count == 1 && copy[0].IsAtomicCode;
                drafts.Add(BuildDraft(copy, isAtomicCode: isAtomic));
                active.Clear();
            }
        }

        for (var i = 0; i < items.Count; i++)
        {
            var item = items[i];
            var prob = probs[i];

            if (item.IsAtomicCode && item.TokenCount > _config.MaxTokens)
            {
                FlushActive();
                drafts.Add(BuildDraft(new List<RenderedBlock> { item }, isAtomicCode: true));
                continue;
            }

            if (item.Block.BlockType == BlockType.Table
                && _config.RepeatTableHeaders
                && item.TokenCount > _config.MaxTokens)
            {
                FlushActive();
                var parts = TableSplitter.SplitMarkdownTable(item.Text, _config.MaxTokens, _tokenCounter);
                foreach (var part in parts)
                {
                    var partItem = new RenderedBlock(
                        item.Block,
                        part,
                        _tokenCounter.CountTokens(part),
                        IsAtomicCode: false,
                        IsTableSplit: true);
                    drafts.Add(BuildDraft(new List<RenderedBlock> { partItem }, isTableSplit: true));
                }
                continue;
            }

            if (item.TokenCount > _config.MaxTokens)
            {
                FlushActive();
                foreach (var piece in SplitProseWithOverlap(item.Text))
                {
                    var pieceItem = new RenderedBlock(
                        item.Block,
                        piece,
                        _tokenCounter.CountTokens(piece));
                    drafts.Add(BuildDraft(new List<RenderedBlock> { pieceItem }));
                }
                continue;
            }

            if (active.Count > 0)
            {
                var hitBoundary = prob >= _config.BoundaryThreshold;
                var candidateText = string.Join("\n\n", active.Select(static b => b.Text).Append(item.Text));
                var exceedsMax = _tokenCounter.CountTokens(candidateText) > _config.MaxTokens;
                if (hitBoundary || exceedsMax)
                {
                    FlushActive();
                }
            }

            active.Add(item);
        }

        FlushActive();
        return drafts;
    }

    private List<ChunkDraft> MergeTinyDrafts(List<ChunkDraft> drafts)
    {
        if (drafts.Count <= 1)
        {
            return drafts;
        }

        var merged = new List<ChunkDraft>(drafts.Count);
        foreach (var curr in drafts)
        {
            if (merged.Count > 0
                && (merged[^1].TokenCount < _config.MinTokens || curr.TokenCount < _config.MinTokens)
                && CanMergeDrafts(merged[^1], curr))
            {
                var prev = merged[^1];
                merged.RemoveAt(merged.Count - 1);
                var combined = new List<RenderedBlock>(prev.Blocks.Count + curr.Blocks.Count);
                combined.AddRange(prev.Blocks);
                combined.AddRange(curr.Blocks);
                merged.Add(BuildDraft(combined));
                continue;
            }

            merged.Add(curr);
        }

        return merged;
    }

    private bool CanMergeDrafts(ChunkDraft left, ChunkDraft right)
    {
        if (left.IsTableSplit || right.IsTableSplit)
        {
            return false;
        }
        if ((left.IsAtomicCode && left.TokenCount > _config.MaxTokens)
            || (right.IsAtomicCode && right.TokenCount > _config.MaxTokens))
        {
            return false;
        }

        var leftHp = left.HeadingPath;
        var rightHp = right.HeadingPath;
        var sameSection = leftHp.SequenceEqual(rightHp);
        var headingLeadsIntoChild = left.IsHeadingOnly
            && (leftHp.Count == 0 || StartsWithPath(rightHp, leftHp));

        if (!sameSection && !headingLeadsIntoChild)
        {
            return false;
        }

        var mergedText = $"{left.Text}\n\n{right.Text}";
        return _tokenCounter.CountTokens(mergedText) <= _config.MaxTokens;
    }

    private List<ChunkDraft> EnforceMaxTokensGuard(List<ChunkDraft> drafts)
    {
        var guarded = new List<ChunkDraft>(drafts.Count);
        foreach (var draft in drafts)
        {
            if (draft.IsAtomicCode || draft.IsTableSplit)
            {
                guarded.Add(draft);
                continue;
            }
            if (draft.HasTable && _config.RepeatTableHeaders && draft.TokenCount <= _config.MaxTokens)
            {
                guarded.Add(draft);
                continue;
            }
            if (draft.TokenCount <= _config.MaxTokens)
            {
                guarded.Add(draft);
                continue;
            }

            var anchor = draft.Blocks[0].Block;
            foreach (var piece in SplitProseWithOverlap(draft.Text))
            {
                var pieceItem = new RenderedBlock(anchor, piece, _tokenCounter.CountTokens(piece));
                guarded.Add(BuildDraft(new List<RenderedBlock> { pieceItem }));
            }
        }

        return guarded;
    }

    private IReadOnlyList<string> SplitProseWithOverlap(string text)
    {
        if (_tokenCounter.CountTokens(text) <= _config.MaxTokens)
        {
            return new[] { text };
        }

        var sentences = SentenceSplitRegex()
            .Split(text.Trim())
            .Where(static s => !string.IsNullOrWhiteSpace(s))
            .ToList();

        if (sentences.Count <= 1)
        {
            return _tokenCounter.SplitByTokens(text, _config.MaxTokens, _config.OverlapTokens);
        }

        var chunks = new List<string>();
        var current = new List<string>();

        foreach (var sentence in sentences)
        {
            var candidate = current.Count == 0
                ? sentence
                : $"{string.Join(' ', current)} {sentence}";

            if (_tokenCounter.CountTokens(candidate) <= _config.MaxTokens)
            {
                current.Add(sentence);
                continue;
            }

            if (current.Count > 0)
            {
                chunks.Add(string.Join(' ', current));
                var overlapSentences = new List<string>();
                if (_config.OverlapTokens > 0)
                {
                    for (var i = current.Count - 1; i >= 0; i--)
                    {
                        var trial = overlapSentences.Count == 0
                            ? current[i]
                            : $"{current[i]} {string.Join(' ', overlapSentences)}";
                        if (_tokenCounter.CountTokens(trial) <= _config.OverlapTokens)
                        {
                            overlapSentences.Insert(0, current[i]);
                        }
                        else
                        {
                            break;
                        }
                    }
                }
                current = overlapSentences;
            }

            if (_tokenCounter.CountTokens(sentence) <= _config.MaxTokens)
            {
                var withOverlap = current.Count == 0
                    ? sentence
                    : $"{string.Join(' ', current)} {sentence}";
                if (_tokenCounter.CountTokens(withOverlap) <= _config.MaxTokens)
                {
                    current.Add(sentence);
                }
                else
                {
                    current = new List<string> { sentence };
                }
            }
            else
            {
                current.Clear();
                chunks.AddRange(_tokenCounter.SplitByTokens(sentence, _config.MaxTokens, _config.OverlapTokens));
            }
        }

        if (current.Count > 0)
        {
            chunks.Add(string.Join(' ', current));
        }

        return chunks;
    }

    private IReadOnlyList<PorulChunk> FinalizeChunks(DocumentIr doc, IReadOnlyList<ChunkDraft> drafts)
    {
        var chunks = new List<PorulChunk>(drafts.Count);
        for (var i = 0; i < drafts.Count; i++)
        {
            var draft = drafts[i];
            var rawContent = draft.Text;
            var headingPath = draft.HeadingPath;
            var embedText = _config.IncludeHeadingContext && headingPath.Count > 0
                ? $"[Section: {string.Join(" / ", headingPath)}]\n\n{rawContent}"
                : rawContent;

            var pageNumbers = draft.Blocks
                .Where(static b => b.Block.PageNumber.HasValue)
                .Select(static b => b.Block.PageNumber!.Value)
                .Distinct()
                .OrderBy(static p => p)
                .ToArray();

            var startChar = draft.Blocks.Min(static b => b.Block.StartChar);
            var endChar = draft.Blocks.Max(static b => b.Block.EndChar);
            var (blockType, chunkTypeLabel) = DetermineTypes(draft.Blocks);

            var metadata = new Dictionary<string, object?>
            {
                ["source"] = doc.Source,
                ["doc_id"] = doc.DocId,
                ["format"] = doc.Format,
                ["chunk_index"] = i,
                ["chunk_type"] = chunkTypeLabel,
                ["has_table"] = draft.Blocks.Any(static b => b.Block.BlockType == BlockType.Table),
                ["has_code"] = draft.Blocks.Any(static b => b.Block.BlockType == BlockType.Code),
                ["has_images"] = draft.Blocks.Any(static b => b.Block.BlockType == BlockType.Image),
                ["page_numbers"] = pageNumbers
            };

            chunks.Add(new PorulChunk
            {
                ChunkId = $"{doc.DocId}-chunk-{i:D4}",
                DocumentId = doc.DocId,
                Index = i,
                RawContent = rawContent,
                EmbedText = embedText,
                HeadingPath = headingPath,
                BlockType = blockType,
                TokenCount = draft.TokenCount,
                StartChar = startChar,
                EndChar = endChar,
                Metadata = metadata
            });
        }

        return chunks;
    }

    private ChunkDraft BuildDraft(
        List<RenderedBlock> blocks,
        bool isAtomicCode = false,
        bool isTableSplit = false)
    {
        var text = string.Join("\n\n", blocks.Select(static b => b.Text));
        var tokenCount = blocks.Count == 1
            ? blocks[0].TokenCount
            : _tokenCounter.CountTokens(text);

        return new ChunkDraft
        {
            Blocks = blocks,
            Text = text,
            TokenCount = tokenCount,
            IsAtomicCode = isAtomicCode,
            IsTableSplit = isTableSplit
        };
    }

    private static IReadOnlyList<string> ResolveHeadingPath(IReadOnlyList<RenderedBlock> items)
    {
        var nonEmpty = items
            .Select(static item => item.Block.HeadingPath)
            .Where(static hp => hp.Count > 0)
            .ToList();

        if (nonEmpty.Count == 0)
        {
            return Array.Empty<string>();
        }

        var first = nonEmpty[0];
        var last = nonEmpty[^1];
        return StartsWithPath(last, first) ? last : first;
    }

    private static bool StartsWithPath(IReadOnlyList<string> candidate, IReadOnlyList<string> prefix)
    {
        if (candidate.Count < prefix.Count)
        {
            return false;
        }
        for (var i = 0; i < prefix.Count; i++)
        {
            if (!string.Equals(candidate[i], prefix[i], StringComparison.Ordinal))
            {
                return false;
            }
        }
        return true;
    }

    private static (BlockType Primary, string Label) DetermineTypes(IReadOnlyList<RenderedBlock> items)
    {
        var nonHeading = items
            .Where(static item => item.Block.BlockType != BlockType.Heading)
            .Select(static item => item.Block.BlockType)
            .Distinct()
            .ToList();

        if (nonHeading.Count == 1)
        {
            var only = nonHeading[0];
            return (only, only.ToString().ToLowerInvariant());
        }
        if (nonHeading.Count == 0)
        {
            return (BlockType.Heading, "heading");
        }
        return (nonHeading[0], "mixed");
    }
}
