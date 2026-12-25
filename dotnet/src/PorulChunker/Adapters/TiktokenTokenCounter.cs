using Microsoft.ML.Tokenizers;
using PorulChunker.Core;

namespace PorulChunker.Adapters;

/// <summary>
/// <see cref="ITokenCounter"/> backed by <c>Microsoft.ML.Tokenizers.TiktokenTokenizer</c>
/// (<c>cl100k_base</c> by default).
/// </summary>
public sealed class TiktokenTokenCounter : ITokenCounter
{
    private readonly Tokenizer _tokenizer;

    /// <summary>
    /// Name of the active tiktoken encoding.
    /// </summary>
    public string EncodingName { get; }

    /// <summary>
    /// Initialize a token counter for the given tiktoken encoding (default: <c>cl100k_base</c>).
    /// </summary>
    public TiktokenTokenCounter(string encodingName = "cl100k_base")
    {
        if (string.IsNullOrWhiteSpace(encodingName))
        {
            throw new ArgumentException("Encoding name cannot be empty.", nameof(encodingName));
        }

        EncodingName = encodingName.Trim();
        _tokenizer = TiktokenTokenizer.CreateForEncoding(EncodingName);
    }

    /// <inheritdoc />
    public int CountTokens(string text)
    {
        if (string.IsNullOrEmpty(text))
        {
            return 0;
        }
        return _tokenizer.CountTokens(text);
    }

    /// <inheritdoc />
    public IReadOnlyList<string> SplitByTokens(string text, int maxTokens, int overlapTokens = 0)
    {
        if (maxTokens <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(maxTokens), "maxTokens must be positive.");
        }
        if (overlapTokens < 0 || overlapTokens >= maxTokens)
        {
            throw new ArgumentOutOfRangeException(
                nameof(overlapTokens),
                "overlapTokens must satisfy 0 <= overlapTokens < maxTokens.");
        }
        if (string.IsNullOrEmpty(text))
        {
            return Array.Empty<string>();
        }

        var tokenIds = _tokenizer.EncodeToIds(text);
        if (tokenIds.Count <= maxTokens)
        {
            return new[] { text };
        }

        var step = maxTokens - overlapTokens;
        var slices = new List<string>();
        var idArray = tokenIds as int[] ?? tokenIds.ToArray();

        for (var start = 0; start < idArray.Length; start += step)
        {
            var end = Math.Min(start + maxTokens, idArray.Length);
            var decoded = _tokenizer.Decode(idArray[start..end]);
            if (!string.IsNullOrEmpty(decoded))
            {
                slices.Add(decoded);
            }
            if (end >= idArray.Length)
            {
                break;
            }
        }

        return slices;
    }
}
