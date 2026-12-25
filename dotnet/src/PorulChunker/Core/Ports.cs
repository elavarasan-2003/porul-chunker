namespace PorulChunker.Core;

/// <summary>
/// Port for parsing raw document text into an immutable <see cref="DocumentIr"/>.
/// </summary>
public interface IDocumentParser
{
    /// <summary>
    /// Parse <paramref name="content"/> into ordered structural blocks.
    /// </summary>
    DocumentIr Parse(string content, string documentId = "doc", string source = "<raw_text>");
}

/// <summary>
/// Port for predicting semantic split probabilities in [0.0, 1.0] aligned with blocks.
/// </summary>
public interface IBoundaryDetector
{
    /// <summary>
    /// Return boundary probabilities in [0.0, 1.0] aligned with <paramref name="blocks"/>.
    /// Index 0 is always 0.0.
    /// </summary>
    IReadOnlyList<double> PredictBoundaries(IReadOnlyList<DocumentBlock> blocks);
}

/// <summary>
/// Port for counting tokens and splitting oversized prose within a token budget.
/// </summary>
public interface ITokenCounter
{
    /// <summary>
    /// Count the exact number of tokens in <paramref name="text"/>.
    /// </summary>
    int CountTokens(string text);

    /// <summary>
    /// Split <paramref name="text"/> into consecutive segments of at most <paramref name="maxTokens"/>
    /// with optional <paramref name="overlapTokens"/> overlap.
    /// </summary>
    IReadOnlyList<string> SplitByTokens(string text, int maxTokens, int overlapTokens = 0);
}
