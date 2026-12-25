using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using Markdig;
using Markdig.Extensions.Tables;
using Markdig.Syntax;
using Markdig.Syntax.Inlines;
using PorulChunker.Core;

namespace PorulChunker.Adapters;

/// <summary>
/// <see cref="IDocumentParser"/> implementation backed by Markdig with GFM pipe-table support,
/// YAML frontmatter stripping, heading-path tracking, and docs-directive cleanup.
/// </summary>
public sealed partial class MarkdownDocumentParser : IDocumentParser
{
    private readonly MarkdownPipeline _pipeline;

    [GeneratedRegex(@"^---\s*$")]
    private static partial Regex YamlOpenRegex();

    [GeneratedRegex(@"^(?:---|\.\.\.)\s*$")]
    private static partial Regex YamlCloseRegex();

    [GeneratedRegex(@"^\s*(`{3,}|~{3,})")]
    private static partial Regex FenceOpenRegex();

    [GeneratedRegex(@"^#{1,6}\s+")]
    private static partial Regex LeadingHashRegex();

    [GeneratedRegex(@"\s*\{\s*#[A-Za-z0-9_.:-]+(?:\s+\.[A-Za-z0-9_-]+)*\s*\}")]
    private static partial Regex HeadingAnchorRegex();

    [GeneratedRegex(@"\{\*.*?\*\}", RegexOptions.Singleline)]
    private static partial Regex MkDocsIncludeRegex();

    [GeneratedRegex(@":::code\b.*?:::", RegexOptions.Singleline)]
    private static partial Regex DocFxCodeRegex();

    [GeneratedRegex(@"\[!INCLUDE\s*(?:\[[^\]]*\]\([^)]*\)|[^\]]*)\]", RegexOptions.IgnoreCase)]
    private static partial Regex DocFxIncludeRegex();

    [GeneratedRegex(@"^\s*:::zone(?:-end)?\b[^\n]*$", RegexOptions.IgnoreCase)]
    private static partial Regex DocFxZoneLineRegex();

    [GeneratedRegex(@"<img\b", RegexOptions.IgnoreCase)]
    private static partial Regex HtmlImgRegex();

    [GeneratedRegex(@"\s+")]
    private static partial Regex MultiSpaceRegex();

    /// <summary>
    /// Initialize a new <see cref="MarkdownDocumentParser"/> with GFM pipe tables enabled.
    /// </summary>
    public MarkdownDocumentParser()
    {
        _pipeline = new MarkdownPipelineBuilder()
            .UsePipeTables()
            .Build();
    }

    /// <inheritdoc />
    public DocumentIr Parse(string content, string documentId = "doc", string source = "<raw_text>")
    {
        ArgumentNullException.ThrowIfNull(content);

        var (body, frontmatter) = StripYamlFrontmatter(content);
        var cleaned = StripDocsDirectives(body);
        var docId = string.IsNullOrWhiteSpace(documentId) ? MakeDocId(cleaned) : documentId;

        if (string.IsNullOrWhiteSpace(cleaned))
        {
            return new DocumentIr
            {
                DocId = docId,
                Source = source,
                Format = "markdown",
                Blocks = Array.Empty<DocumentBlock>(),
                HasImages = false
            };
        }

        var markdownDoc = Markdown.Parse(cleaned, _pipeline);
        var blocks = new List<DocumentBlock>();
        var headingStack = new List<(int Level, string Title)>();
        var hasImages = false;
        var blockIndex = 0;

        string[] CurrentHeadingPath() =>
            headingStack.Where(static h => !string.IsNullOrEmpty(h.Title))
                .Select(static h => h.Title)
                .ToArray();

        void AddBlock(
            BlockType type,
            string blockContent,
            int startChar,
            int endChar,
            int? level = null,
            string? language = null,
            IReadOnlyDictionary<string, object?>? metadata = null)
        {
            blocks.Add(new DocumentBlock
            {
                BlockId = $"{docId}::blk-{blockIndex:D4}",
                BlockType = type,
                Content = blockContent,
                Level = level,
                HeadingPath = CurrentHeadingPath(),
                Language = language,
                StartChar = startChar,
                EndChar = endChar,
                Metadata = metadata ?? new Dictionary<string, object?>()
            });
            blockIndex++;
        }

        foreach (var node in markdownDoc)
        {
            var start = Math.Max(0, node.Span.Start);
            var end = Math.Min(cleaned.Length, node.Span.End + 1);
            var rawSlice = end > start ? cleaned[start..end].Trim() : string.Empty;

            if (node is HeadingBlock heading)
            {
                var headingText = CleanHeadingText(ExtractInlineText(heading.Inline));
                if (!string.IsNullOrEmpty(headingText))
                {
                    while (headingStack.Count > 0 && headingStack[^1].Level >= heading.Level)
                    {
                        headingStack.RemoveAt(headingStack.Count - 1);
                    }
                    headingStack.Add((heading.Level, headingText));
                    AddBlock(BlockType.Heading, headingText, start, end, level: heading.Level);
                }
                continue;
            }

            if (node is FencedCodeBlock fenced)
            {
                var info = fenced.Info?.Trim();
                var lang = string.IsNullOrEmpty(info) ? null : info.Split(' ', StringSplitOptions.RemoveEmptyEntries)[0];
                if (!string.IsNullOrWhiteSpace(rawSlice))
                {
                    AddBlock(BlockType.Code, rawSlice, start, end, language: lang);
                }
                continue;
            }

            if (node is CodeBlock indentedCode)
            {
                var codeText = indentedCode.Lines.ToString().TrimEnd();
                if (!string.IsNullOrWhiteSpace(codeText))
                {
                    AddBlock(BlockType.Code, codeText, start, end);
                }
                continue;
            }

            if (node is Table)
            {
                if (!string.IsNullOrWhiteSpace(rawSlice))
                {
                    AddBlock(BlockType.Table, rawSlice, start, end);
                }
                continue;
            }

            if (node is ListBlock listBlock)
            {
                foreach (var itemNode in listBlock)
                {
                    if (itemNode is ListItemBlock listItem)
                    {
                        var itemStart = Math.Max(0, listItem.Span.Start);
                        var itemEnd = Math.Min(cleaned.Length, listItem.Span.End + 1);
                        var itemSlice = itemEnd > itemStart ? cleaned[itemStart..itemEnd].Trim() : string.Empty;
                        if (!string.IsNullOrWhiteSpace(itemSlice))
                        {
                            if (ContainsImage(listItem))
                            {
                                hasImages = true;
                            }
                            AddBlock(BlockType.ListItem, itemSlice, itemStart, itemEnd);
                        }
                    }
                }
                continue;
            }

            if (node is QuoteBlock)
            {
                if (!string.IsNullOrWhiteSpace(rawSlice))
                {
                    AddBlock(BlockType.Quote, rawSlice, start, end);
                }
                continue;
            }

            if (node is ParagraphBlock paragraph)
            {
                var soleImage = TryExtractSoleImage(paragraph.Inline);
                if (soleImage is not null)
                {
                    hasImages = true;
                    var (alt, src) = soleImage.Value;
                    var label = !string.IsNullOrEmpty(alt) ? alt : (!string.IsNullOrEmpty(src) ? src : "image");
                    AddBlock(
                        BlockType.Image,
                        $"[Image: {label}]",
                        start,
                        end,
                        metadata: new Dictionary<string, object?> { ["alt"] = alt, ["src"] = src });
                    continue;
                }

                if (ContainsImage(paragraph.Inline))
                {
                    hasImages = true;
                }

                if (!string.IsNullOrWhiteSpace(rawSlice))
                {
                    AddBlock(BlockType.Paragraph, rawSlice, start, end);
                }
                continue;
            }

            if (node is HtmlBlock && !string.IsNullOrWhiteSpace(rawSlice))
            {
                if (HtmlImgRegex().IsMatch(rawSlice))
                {
                    hasImages = true;
                }
                AddBlock(
                    BlockType.Paragraph,
                    rawSlice,
                    start,
                    end,
                    metadata: new Dictionary<string, object?> { ["html_block"] = true });
            }
        }

        var docMeta = new Dictionary<string, object?>();
        if (!string.IsNullOrEmpty(frontmatter))
        {
            docMeta["frontmatter"] = frontmatter;
        }

        return new DocumentIr
        {
            DocId = docId,
            Source = source,
            Format = "markdown",
            Blocks = blocks,
            HasImages = hasImages,
            Metadata = docMeta
        };
    }

    private static (string Body, string? Frontmatter) StripYamlFrontmatter(string text)
    {
        var normalized = text.TrimStart('\uFEFF').Replace("\r\n", "\n", StringComparison.Ordinal).Replace('\r', '\n');
        var lines = normalized.Split('\n');
        if (lines.Length == 0 || !YamlOpenRegex().IsMatch(lines[0]))
        {
            return (normalized, null);
        }

        for (var i = 1; i < lines.Length; i++)
        {
            if (YamlCloseRegex().IsMatch(lines[i]))
            {
                var frontmatter = string.Join('\n', lines[1..i]).Trim();
                var body = string.Join('\n', lines[(i + 1)..]);
                return (body, frontmatter);
            }
        }

        return (normalized, null);
    }

    private static string StripDocsDirectives(string markdownText)
    {
        var lines = markdownText.Split('\n');
        var segments = new List<(bool IsFence, List<string> Lines)>();
        var current = new List<string>();
        var inFence = false;
        var fenceChar = '\0';
        var fenceLen = 0;

        foreach (var line in lines)
        {
            if (!inFence)
            {
                var match = FenceOpenRegex().Match(line);
                if (match.Success && !line.StartsWith("    ", StringComparison.Ordinal) && !line.StartsWith('\t'))
                {
                    if (current.Count > 0)
                    {
                        segments.Add((false, current));
                        current = new List<string>();
                    }
                    var marker = match.Groups[1].Value;
                    inFence = true;
                    fenceChar = marker[0];
                    fenceLen = marker.Length;
                    current.Add(line);
                    continue;
                }
                current.Add(line);
            }
            else
            {
                current.Add(line);
                var trimmed = line.Trim();
                if (trimmed.Length >= fenceLen && trimmed.All(c => c == fenceChar))
                {
                    segments.Add((true, current));
                    current = new List<string>();
                    inFence = false;
                    fenceChar = '\0';
                    fenceLen = 0;
                }
            }
        }

        if (current.Count > 0)
        {
            segments.Add((inFence, current));
        }

        var cleanedSegments = new List<string>(segments.Count);
        foreach (var (isFence, segLines) in segments)
        {
            if (isFence)
            {
                cleanedSegments.Add(string.Join('\n', segLines));
                continue;
            }

            var filtered = segLines.Where(static l =>
                l.StartsWith("    ", StringComparison.Ordinal)
                || l.StartsWith('\t')
                || !DocFxZoneLineRegex().IsMatch(l));

            var text = string.Join('\n', filtered);
            text = MkDocsIncludeRegex().Replace(text, string.Empty);
            text = DocFxCodeRegex().Replace(text, string.Empty);
            text = DocFxIncludeRegex().Replace(text, string.Empty);
            cleanedSegments.Add(text);
        }

        return string.Join('\n', cleanedSegments);
    }

    private static string CleanHeadingText(string text)
    {
        var cleaned = LeadingHashRegex().Replace(text.Trim(), string.Empty);
        cleaned = HeadingAnchorRegex().Replace(cleaned, string.Empty);
        return MultiSpaceRegex().Replace(cleaned, " ").Trim();
    }

    private static string ExtractInlineText(ContainerInline? container)
    {
        if (container is null)
        {
            return string.Empty;
        }

        var parts = new List<string>();
        var boundaryCrossed = false;

        void Walk(Inline? inline)
        {
            for (var node = inline; node is not null; node = node.NextSibling)
            {
                switch (node)
                {
                    case LiteralInline literal:
                        AppendPiece(parts, literal.Content.ToString(), ref boundaryCrossed, isDelimited: false);
                        break;
                    case CodeInline codeInline:
                        AppendPiece(parts, codeInline.Content, ref boundaryCrossed, isDelimited: true);
                        break;
                    case LineBreakInline:
                        parts.Add(" ");
                        boundaryCrossed = false;
                        break;
                    case LinkInline link:
                        if (link.IsImage)
                        {
                            var altText = ExtractInlineText(link);
                            AppendPiece(parts, altText, ref boundaryCrossed, isDelimited: true);
                        }
                        else
                        {
                            boundaryCrossed = true;
                            Walk(link.FirstChild);
                            boundaryCrossed = true;
                        }
                        break;
                    case ContainerInline nested:
                        Walk(nested.FirstChild);
                        break;
                }
            }
        }

        Walk(container.FirstChild);
        var joined = string.Concat(parts);
        joined = MkDocsIncludeRegex().Replace(joined, string.Empty);
        joined = DocFxCodeRegex().Replace(joined, string.Empty);
        joined = DocFxIncludeRegex().Replace(joined, string.Empty);
        return MultiSpaceRegex().Replace(joined, " ").Trim();
    }

    private static void AppendPiece(
        List<string> parts,
        string piece,
        ref bool boundaryCrossed,
        bool isDelimited)
    {
        if (string.IsNullOrEmpty(piece))
        {
            if (isDelimited)
            {
                boundaryCrossed = true;
            }
            return;
        }

        if ((boundaryCrossed || isDelimited) && parts.Count > 0)
        {
            var prev = parts[^1][^1];
            var next = piece[0];
            if (!char.IsWhiteSpace(prev) && !char.IsWhiteSpace(next) && NeedsBoundarySpace(prev, next))
            {
                parts.Add(" ");
            }
        }

        parts.Add(piece);
        boundaryCrossed = isDelimited;
    }

    private static bool NeedsBoundarySpace(char prevChar, char nextChar)
    {
        var prevWord = char.IsLetterOrDigit(prevChar) || prevChar is '_' or ')' or ']';
        var nextWord = char.IsLetterOrDigit(nextChar) || nextChar is '_' or '/' or '(' or '[';
        return prevWord && nextWord;
    }

    private static (string Alt, string Src)? TryExtractSoleImage(ContainerInline? container)
    {
        if (container is null)
        {
            return null;
        }

        LinkInline? soleImg = null;
        foreach (var child in container)
        {
            if (child is LiteralInline lit && string.IsNullOrWhiteSpace(lit.Content.ToString()))
            {
                continue;
            }
            if (child is LineBreakInline)
            {
                continue;
            }
            if (child is LinkInline link && link.IsImage && soleImg is null)
            {
                soleImg = link;
                continue;
            }
            return null;
        }

        if (soleImg is null)
        {
            return null;
        }

        var alt = ExtractInlineText(soleImg).Trim();
        var src = soleImg.Url?.Trim() ?? string.Empty;
        return (alt, src);
    }

    private static bool ContainsImage(ContainerInline? container)
    {
        if (container is null)
        {
            return false;
        }
        foreach (var child in container.FindDescendants<LinkInline>())
        {
            if (child.IsImage)
            {
                return true;
            }
        }
        return false;
    }

    private static bool ContainsImage(ContainerBlock block)
    {
        foreach (var leaf in block.Descendants().OfType<LeafBlock>())
        {
            if (ContainsImage(leaf.Inline))
            {
                return true;
            }
        }
        return false;
    }

    private static string MakeDocId(string text)
    {
        var hash = SHA256.HashData(Encoding.UTF8.GetBytes(text));
        return $"md-{Convert.ToHexString(hash)[..12].ToLowerInvariant()}";
    }
}
