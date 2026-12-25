using System.Net;
using System.Text;
using PorulChunker.Adapters;
using PorulChunker.Core;

namespace PorulChunker.Tests;

public sealed class PorulChunkerCoreTests
{
    [Fact]
    public void MarkdownParser_ExtractsFrontmatterHeadingsCodeTablesListsQuotesAndImages()
    {
        var md = """
            ---
            title: Architecture
            ---

            # Overview { #overview }

            Intro paragraph with `inline` code.

            {* ../../docs_src/ignore_me.py *}

            ## Data Layer

            - First item
            - Second item

            > Quoted note here.

            ```csharp
            public static int Add(int a, int b) => a + b;
            ```

            | ColA | ColB |
            | --- | --- |
            | 1 | 2 |

            ![Diagram](diagram.png)
            """;

        var parser = new MarkdownDocumentParser();
        var doc = parser.Parse(md, documentId: "arch");

        Assert.Equal("arch", doc.DocId);
        Assert.Equal("markdown", doc.Format);
        Assert.True(doc.HasImages);
        Assert.Contains("title: Architecture", doc.Metadata["frontmatter"]?.ToString());

        var heading = Assert.Single(doc.Blocks, b => b.BlockType == BlockType.Heading && b.Level == 1);
        Assert.Equal("Overview", heading.Content);
        Assert.Equal(new[] { "Overview" }, heading.HeadingPath);

        var code = Assert.Single(doc.Blocks, b => b.BlockType == BlockType.Code);
        Assert.Equal("csharp", code.Language);
        Assert.Equal(new[] { "Overview", "Data Layer" }, code.HeadingPath);
        Assert.Contains("public static int Add", code.Content);

        var table = Assert.Single(doc.Blocks, b => b.BlockType == BlockType.Table);
        Assert.Contains("| ColA | ColB |", table.Content);

        Assert.Equal(2, doc.Blocks.Count(b => b.BlockType == BlockType.ListItem));
        Assert.Single(doc.Blocks, b => b.BlockType == BlockType.Quote);
        Assert.Single(doc.Blocks, b => b.BlockType == BlockType.Image);
        Assert.DoesNotContain(doc.Blocks, b => b.Content.Contains("{*", StringComparison.Ordinal));
    }

    [Fact]
    public void ChunkPlanner_PreservesAtomicCodeAndRepeatsTableHeaders()
    {
        var tableRows = string.Join(
            '\n',
            Enumerable.Range(0, 35).Select(i => $"| {i:D2} | service-{i:D2} | healthy batch {i} |"));

        var bigCodeLines = string.Join(
            '\n',
            Enumerable.Range(0, 40).Select(i => $"Console.WriteLine(\"line_{i}_payload_token\");"));

        var md = $"""
            # Service Guide

            ## Status Matrix

            | ID | Service | Status |
            | --- | --- | --- |
            {tableRows}

            ## Example Code

            ```csharp
            {bigCodeLines}
            ```
            """;

        using var client = PorulChunkerClient.CreateHeuristic(new ChunkingConfig
        {
            MinTokens = 16,
            MaxTokens = 120,
            IncludeHeadingContext = true,
            PreserveCodeBlocksAtomically = true,
            RepeatTableHeaders = true
        });

        var chunks = client.ChunkMarkdown(md, documentId: "svc");

        var tableChunks = chunks.Where(c => (bool)(c.Metadata["has_table"] ?? false)).ToList();
        Assert.True(tableChunks.Count >= 3);
        foreach (var tc in tableChunks)
        {
            var lines = tc.RawContent.Split('\n');
            Assert.Equal("| ID | Service | Status |", lines[0]);
            Assert.Equal("| --- | --- | --- |", lines[1]);
            Assert.True(tc.TokenCount <= 120);
            Assert.StartsWith("[Section: Service Guide / Status Matrix]\n\n", tc.EmbedText);
        }

        var codeChunk = Assert.Single(chunks, c => c.BlockType == BlockType.Code);
        Assert.Contains("line_0_payload_token", codeChunk.RawContent);
        Assert.Contains("line_39_payload_token", codeChunk.RawContent);
        Assert.True(codeChunk.TokenCount > 120);
        Assert.StartsWith("[Section: Service Guide / Example Code]\n\n", codeChunk.EmbedText);
    }

    [Fact]
    public void ChunkPlanner_SplitsOversizedProseWithSentenceOverlapAndValidatesConfig()
    {
        var invalidMinMax = new ChunkingConfig { MinTokens = 100, MaxTokens = 100 };
        Assert.Throws<ArgumentException>(() => invalidMinMax.Validate());

        var sentences = string.Join(
            ' ',
            Enumerable.Range(0, 25).Select(i => $"Sentence number {i} discusses distributed consensus protocols."));

        using var client = PorulChunkerClient.CreateHeuristic(new ChunkingConfig
        {
            MinTokens = 16,
            MaxTokens = 80,
            OverlapTokens = 20
        });

        var chunks = client.ChunkMarkdown(sentences, documentId: "prose");
        Assert.True(chunks.Count >= 3);
        Assert.All(chunks, c => Assert.True(c.TokenCount <= 80));
        // Sentence overlap repeats the trailing sentence from chunk 0 at the start of chunk 1.
        var lastTokenizedMarker = chunks[0].RawContent.Split("Sentence number ")[^1].Split(' ')[0];
        Assert.Contains($"Sentence number {lastTokenizedMarker}", chunks[1].RawContent);
    }

    [Fact]
    public void SlidingWindowPacker_TruncatesHeadTailCoversAllUnitsAndPadsBatchDynamically()
    {
        var longTokens = Enumerable.Range(1, 200).ToArray();
        var capped = SlidingWindowPacker.TruncateUnitTokens(longTokens, 96);
        Assert.Equal(96, capped.Length);
        Assert.Equal(Enumerable.Range(1, 48), capped[..48]);
        Assert.Equal(Enumerable.Range(153, 48), capped[48..]);

        var texts = Enumerable.Range(0, 12)
            .Select(i => string.Join(' ', Enumerable.Range(0, 20).Select(k => $"u{i}_{k}")))
            .ToArray();

        var windows = SlidingWindowPacker.PackInferenceWindows(
            texts,
            s => s.Split(' ').Select((_, idx) => 500 + idx).ToArray(),
            maxSeqLen: 100,
            leftContextUnits: 1,
            rightContextUnits: 1,
            maxUnitTokens: 30);

        Assert.True(windows.Count >= 3);
        var coveredTargets = windows.SelectMany(w => w.TargetUnitIndices).ToArray();
        Assert.Equal(Enumerable.Range(0, 12), coveredTargets);

        var (flatIds, flatMask, maxLen) = SlidingWindowPacker.PadWindowBatch(windows, padTokenId: 0);
        Assert.True(maxLen <= 100);
        Assert.Equal(windows.Count * maxLen, flatIds.Length);
        Assert.Equal(windows.Count * maxLen, flatMask.Length);
    }

    [Fact]
    public async Task HuggingFaceDownloader_FetchesOnlySelectedFilesIncludingConfigJson()
    {
        var requestedUrls = new List<string>();
        var handler = new FakeHttpHandler(url =>
        {
            requestedUrls.Add(url);
            return new HttpResponseMessage(HttpStatusCode.OK)
            {
                Content = new ByteArrayContent(Encoding.UTF8.GetBytes($"payload:{url}"))
            };
        });

        using var http = new HttpClient(handler);
        var downloader = new HuggingFaceModelDownloader(http);
        var cacheDir = Path.Combine(Path.GetTempPath(), $"porul_dl_{Guid.NewGuid():N}");

        try
        {
            var resolved = await downloader.EnsureModelDownloadedAsync(
                repoId: "elavarasant/porul-chunker-v0.1",
                quantized: true,
                cacheDirectory: cacheDir);

            Assert.Equal(cacheDir, resolved);
            Assert.Equal(
                new[]
                {
                    "https://huggingface.co/elavarasant/porul-chunker-v0.1/resolve/main/config.json",
                    "https://huggingface.co/elavarasant/porul-chunker-v0.1/resolve/main/model_int8.onnx",
                    "https://huggingface.co/elavarasant/porul-chunker-v0.1/resolve/main/vocab.txt",
                    "https://huggingface.co/elavarasant/porul-chunker-v0.1/resolve/main/porul_config.json"
                },
                requestedUrls);

            // Second call hits local disk cache without issuing any HTTP requests.
            await downloader.EnsureModelDownloadedAsync(
                repoId: "elavarasant/porul-chunker-v0.1",
                quantized: true,
                cacheDirectory: cacheDir);
            Assert.Equal(4, requestedUrls.Count);
        }
        finally
        {
            if (Directory.Exists(cacheDir))
            {
                Directory.Delete(cacheDir, recursive: true);
            }
        }
    }

    private sealed class FakeHttpHandler(Func<string, HttpResponseMessage> responder) : HttpMessageHandler
    {
        protected override Task<HttpResponseMessage> SendAsync(
            HttpRequestMessage request,
            CancellationToken cancellationToken)
        {
            var url = request.RequestUri?.ToString() ?? string.Empty;
            return Task.FromResult(responder(url));
        }
    }
}
