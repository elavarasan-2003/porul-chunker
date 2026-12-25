using System.Diagnostics;
using PorulChunker.Adapters;
using PorulChunker.Core;
using Xunit.Abstractions;

namespace PorulChunker.Tests;

public sealed class OnnxParityTests(ITestOutputHelper output)
{
    private const string HeadingFreeSixBlockPassage = """
        PostgreSQL Write-Ahead Logging (WAL) records every page modification to an append-only sequential log before dirty buffers are flushed to disk data files, guaranteeing crash durability and atomic commits.

        During crash recovery, PostgreSQL reads the control file to locate the last valid checkpoint LSN and replays WAL records forward until the database cluster reaches a consistent state.

        In C#, Span<T> provides a type-safe and memory-safe representation of a contiguous region of arbitrary memory, whether located on the stack, unmanaged heap, or inside a managed array.

        Because Span<T> is a ref struct, the compiler enforces stack-only lifetimes so high-throughput parsers and network pipelines can slice UTF-8 buffers without heap allocations or garbage collection pressure.

        Qdrant builds Hierarchical Navigable Small World (HNSW) graphs for approximate nearest-neighbor vector search across multi-layered proximity graphs with configurable ef_construct and m parameters.

        At query time, HNSW traversal starts from the sparse upper layer and greedily descends toward the dense base layer, balancing sub-millisecond recall against RAM footprint and payload filtering.
        """;

    private static string? FindLocalModelDir()
    {
        var current = new DirectoryInfo(AppContext.BaseDirectory);
        while (current is not null)
        {
            var candidate = Path.Combine(current.FullName, "models", "porul-v0.1");
            if (Directory.Exists(candidate) && File.Exists(Path.Combine(candidate, "model_int8.onnx")))
            {
                return candidate;
            }
            current = current.Parent;
        }
        return null;
    }

    [Fact]
    public void OnnxInt8_MatchesPythonBoundaryProbabilitiesAndSplitsHeadingFreePassageIntoThreeChunks()
    {
        var modelDir = FindLocalModelDir();
        if (modelDir is null)
        {
            output.WriteLine("Skipping ONNX integration parity test: models/porul-v0.1 not found.");
            return;
        }

        var parser = new MarkdownDocumentParser();
        var docIr = parser.Parse(HeadingFreeSixBlockPassage, documentId: "parity");
        Assert.Equal(6, docIr.Blocks.Count);

        using var detector = OnnxBoundaryDetector.FromLocalPath(modelDir, quantized: true);
        Assert.Equal(0.55, detector.OptimalThreshold, precision: 4);

        // Warmup
        _ = detector.PredictBoundaries(docIr.Blocks);

        const int runs = 5;
        var sw = Stopwatch.StartNew();
        IReadOnlyList<double> probs = Array.Empty<double>();
        for (var i = 0; i < runs; i++)
        {
            probs = detector.PredictBoundaries(docIr.Blocks);
        }
        sw.Stop();
        var avgMs = sw.Elapsed.TotalMilliseconds / runs;

        output.WriteLine($"[.NET ONNX INT8] avg_infer_ms={avgMs:F2} ms");
        output.WriteLine($"[.NET ONNX INT8] probs=[{string.Join(", ", probs.Select(p => p.ToString("F4")))}]");

        // Verify exact Python v0.1.0 parity: [0.0, 0.2314, 0.5993, 0.2440, 0.5559, 0.5268]
        double[] expectedPythonProbs = [0.0, 0.23141, 0.599252, 0.243967, 0.555895, 0.526822];
        Assert.Equal(expectedPythonProbs.Length, probs.Count);
        Assert.Equal(0.0, probs[0]);
        for (var i = 1; i < expectedPythonProbs.Length; i++)
        {
            Assert.InRange(Math.Abs(probs[i] - expectedPythonProbs[i]), 0.0, 0.002);
        }

        using var client = PorulChunkerClient.CreateFromLocalModel(modelDir, quantized: true);
        Assert.Equal(0.55, client.Config.BoundaryThreshold, precision: 4);

        var chunks = client.ChunkMarkdown(HeadingFreeSixBlockPassage, documentId: "parity");
        output.WriteLine($"[.NET PorulChunkerClient] chunks={chunks.Count}");
        foreach (var c in chunks)
        {
            output.WriteLine($"  [{c.Index}] {c.ChunkId} | tokens={c.TokenCount} | {c.RawContent[..Math.Min(70, c.RawContent.Length)]}...");
        }

        // Exact parity with Python: 3 chunks (70 tokens WAL, 77 tokens Span<T>, 75 tokens HNSW).
        Assert.Equal(3, chunks.Count);
        Assert.Equal(70, chunks[0].TokenCount);
        Assert.Equal(77, chunks[1].TokenCount);
        Assert.Equal(75, chunks[2].TokenCount);
        Assert.Contains("PostgreSQL Write-Ahead Logging", chunks[0].RawContent);
        Assert.Contains("In C#, Span<T>", chunks[1].RawContent);
        Assert.Contains("Qdrant builds Hierarchical Navigable Small World", chunks[2].RawContent);
    }
}
