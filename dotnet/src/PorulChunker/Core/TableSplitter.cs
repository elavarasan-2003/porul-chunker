using System.Text.RegularExpressions;

namespace PorulChunker.Core;

/// <summary>
/// Row-wise Markdown table splitter preserving header and separator rows across sub-chunks.
/// </summary>
public static partial class TableSplitter
{
    [GeneratedRegex(@"^:?-{1,}:?$", RegexOptions.Compiled)]
    private static partial Regex SeparatorCellRegex();

    private static bool IsSeparatorRow(string line)
    {
        if (!line.Contains('|', StringComparison.Ordinal))
        {
            return false;
        }

        var trimmed = line.Trim();
        if (trimmed.StartsWith('|'))
        {
            trimmed = trimmed[1..];
        }
        if (trimmed.EndsWith('|'))
        {
            trimmed = trimmed[..^1];
        }

        var cells = trimmed.Split('|');
        if (cells.Length == 0)
        {
            return false;
        }

        foreach (var cell in cells)
        {
            if (!SeparatorCellRegex().IsMatch(cell.Trim()))
            {
                return false;
            }
        }
        return true;
    }

    private static (string Header, string Separator, List<string> Rows)? ParseMarkdownTable(
        string tableContent)
    {
        var lines = tableContent
            .Replace("\r\n", "\n", StringComparison.Ordinal)
            .Replace('\r', '\n')
            .Split('\n')
            .Select(static l => l.TrimEnd())
            .Where(static l => !string.IsNullOrWhiteSpace(l))
            .ToList();

        if (lines.Count < 3)
        {
            return null;
        }

        var header = lines[0];
        var separator = lines[1];
        if (!header.Contains('|', StringComparison.Ordinal) || !IsSeparatorRow(separator))
        {
            return null;
        }

        return (header, separator, lines.GetRange(2, lines.Count - 2));
    }

    private static IReadOnlyList<string> SplitPlainLines(
        string content,
        int maxTokens,
        ITokenCounter tokenCounter)
    {
        var lines = content
            .Replace("\r\n", "\n", StringComparison.Ordinal)
            .Replace('\r', '\n')
            .Split('\n')
            .Select(static l => l.TrimEnd())
            .Where(static l => !string.IsNullOrWhiteSpace(l))
            .ToList();

        if (lines.Count == 0)
        {
            return Array.Empty<string>();
        }
        if (lines.Count <= 2)
        {
            return tokenCounter.SplitByTokens(string.Join('\n', lines), maxTokens);
        }

        var chunks = new List<string>();
        var current = new List<string>();

        foreach (var line in lines)
        {
            var candidate = current.Count == 0 ? line : string.Join('\n', current) + "\n" + line;
            if (tokenCounter.CountTokens(candidate) <= maxTokens)
            {
                current.Add(line);
                continue;
            }

            if (current.Count > 0)
            {
                chunks.Add(string.Join('\n', current));
                current.Clear();
            }

            if (tokenCounter.CountTokens(line) <= maxTokens)
            {
                current.Add(line);
            }
            else
            {
                chunks.AddRange(tokenCounter.SplitByTokens(line, maxTokens));
            }
        }

        if (current.Count > 0)
        {
            chunks.Add(string.Join('\n', current));
        }

        return chunks;
    }

    /// <summary>
    /// Split an oversized GFM Markdown table row-wise within <paramref name="maxTokens"/>,
    /// repeating the header and separator row at the top of every emitted sub-chunk.
    /// </summary>
    public static IReadOnlyList<string> SplitMarkdownTable(
        string tableContent,
        int maxTokens,
        ITokenCounter tokenCounter)
    {
        if (maxTokens <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(maxTokens), "maxTokens must be positive.");
        }
        ArgumentNullException.ThrowIfNull(tokenCounter);

        var cleaned = tableContent.Trim();
        if (string.IsNullOrEmpty(cleaned))
        {
            return Array.Empty<string>();
        }

        if (tokenCounter.CountTokens(cleaned) <= maxTokens)
        {
            return new[] { cleaned };
        }

        var parsed = ParseMarkdownTable(cleaned);
        if (parsed is null)
        {
            return SplitPlainLines(cleaned, maxTokens, tokenCounter);
        }

        var (header, separator, dataRows) = parsed.Value;
        var headerBlock = $"{header}\n{separator}";

        var subTables = new List<string>();
        var currentRows = new List<string>();

        foreach (var row in dataRows)
        {
            var candidate = currentRows.Count == 0
                ? $"{headerBlock}\n{row}"
                : $"{headerBlock}\n{string.Join('\n', currentRows)}\n{row}";

            if (tokenCounter.CountTokens(candidate) <= maxTokens)
            {
                currentRows.Add(row);
                continue;
            }

            if (currentRows.Count > 0)
            {
                subTables.Add($"{headerBlock}\n{string.Join('\n', currentRows)}");
                currentRows.Clear();
            }

            var singleRowTable = $"{headerBlock}\n{row}";
            if (tokenCounter.CountTokens(singleRowTable) <= maxTokens)
            {
                currentRows.Add(row);
            }
            else
            {
                subTables.Add(singleRowTable);
            }
        }

        if (currentRows.Count > 0)
        {
            subTables.Add($"{headerBlock}\n{string.Join('\n', currentRows)}");
        }

        return subTables;
    }
}
