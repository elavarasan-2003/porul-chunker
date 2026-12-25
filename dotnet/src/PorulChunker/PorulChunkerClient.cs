using PorulChunker.Adapters;
using PorulChunker.Core;

namespace PorulChunker;

/// <summary>
/// High-level ergonomic facade for structure-aware Markdown chunking in .NET.
/// </summary>
public sealed class PorulChunkerClient : IDisposable
{
    private readonly IDocumentParser _parser;
    private readonly IBoundaryDetector _detector;
    private readonly ITokenCounter _tokenCounter;
    private readonly ChunkPlanner _planner;
    private readonly IDisposable? _ownedDetector;
    private bool _disposed;

    /// <summary>
    /// Active chunking configuration.
    /// </summary>
    public ChunkingConfig Config { get; }

    private PorulChunkerClient(
        ChunkingConfig config,
        IDocumentParser parser,
        IBoundaryDetector detector,
        ITokenCounter tokenCounter,
        IDisposable? ownedDetector = null)
    {
        config.Validate();
        Config = config;
        _parser = parser;
        _detector = detector;
        _tokenCounter = tokenCounter;
        _ownedDetector = ownedDetector;
        _planner = new ChunkPlanner(Config, _detector, _tokenCounter);
    }

    /// <summary>
    /// Create a zero-ONNX heuristic client splitting on Markdown headings and structural boundaries.
    /// </summary>
    public static PorulChunkerClient CreateHeuristic(ChunkingConfig? config = null)
    {
        var activeConfig = config ?? new ChunkingConfig();
        return new PorulChunkerClient(
            activeConfig,
            new MarkdownDocumentParser(),
            new HeuristicBoundaryDetector(),
            new TiktokenTokenCounter());
    }

    /// <summary>
    /// Create an ONNX-backed hybrid client from a local model bundle directory.
    /// </summary>
    public static PorulChunkerClient CreateFromLocalModel(
        string modelDir,
        bool quantized = true,
        ChunkingConfig? config = null)
    {
        var detector = OnnxBoundaryDetector.FromLocalPath(modelDir, quantized: quantized);
        var activeConfig = config ?? new ChunkingConfig
        {
            BoundaryThreshold = detector.OptimalThreshold
        };

        return new PorulChunkerClient(
            activeConfig,
            new MarkdownDocumentParser(),
            detector,
            new TiktokenTokenCounter(),
            ownedDetector: detector);
    }

    /// <summary>
    /// Download (or load from cache) the ONNX boundary model from Hugging Face Hub and create a client.
    /// </summary>
    public static async Task<PorulChunkerClient> CreateFromHuggingFaceAsync(
        string repoId = HuggingFaceModelDownloader.DefaultRepoId,
        bool quantized = true,
        ChunkingConfig? config = null,
        CancellationToken ct = default)
    {
        var detector = await OnnxBoundaryDetector.FromHuggingFaceAsync(
            repoId,
            quantized: quantized,
            cancellationToken: ct).ConfigureAwait(false);

        var activeConfig = config ?? new ChunkingConfig
        {
            BoundaryThreshold = detector.OptimalThreshold
        };

        return new PorulChunkerClient(
            activeConfig,
            new MarkdownDocumentParser(),
            detector,
            new TiktokenTokenCounter(),
            ownedDetector: detector);
    }

    /// <summary>
    /// Parse and chunk a Markdown document into structure-aware <see cref="PorulChunk"/> items.
    /// </summary>
    public IReadOnlyList<PorulChunk> ChunkMarkdown(string markdown, string documentId = "doc")
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(markdown);

        if (string.IsNullOrWhiteSpace(markdown))
        {
            return Array.Empty<PorulChunk>();
        }

        var docIr = _parser.Parse(markdown, documentId: documentId);
        return _planner.Assemble(docIr);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        _ownedDetector?.Dispose();
    }
}
