# PorulChunker (.NET)

Native C#/.NET SDK for [`porul-chunker`](https://github.com/elavarasan-2003/porul-chunker) with exact `v0.1.0` parity against the Python library and the INT8 ONNX boundary model [`elavarasant/porul-chunker-v0.1`](https://huggingface.co/elavarasant/porul-chunker-v0.1).

## Installation

```bash
dotnet add package PorulChunker
```

## Quickstart

```csharp
using PorulChunker;

// Automatically caches config.json, model_int8.onnx, vocab.txt, and porul_config.json (~34 MB)
using var client = await PorulChunkerClient.CreateFromHuggingFaceAsync();

var chunks = client.ChunkMarkdown(markdownText, documentId: "architecture-guide");
foreach (var chunk in chunks)
{
    Console.WriteLine($"{chunk.ChunkId} | {chunk.TokenCount} tokens | {chunk.EmbedText}");
}
```

### Local Model or Heuristic Mode

```csharp
using var localClient = PorulChunkerClient.CreateFromLocalModel("models/porul-v0.1", quantized: true);
using var heuristicClient = PorulChunkerClient.CreateHeuristic();
```

## Features

- **Hybrid Structural + Neural INT8 Boundary Detection**: Combines `Markdig` heading structure with `BAAI/bge-small-en-v1.5` sliding-window ONNX inference (`BertTokenizer` + `InferenceSession`).
- **Atomic Code Blocks**: Fenced code blocks are never split mid-function.
- **Table Header Repetition**: Oversized Markdown tables split row-wise while repeating the header and separator row on every sub-chunk.
- **Contextual Breadcrumbs**: `EmbedText` prepends `[Section: H1 / H2]` while `RawContent` preserves clean source blocks.
