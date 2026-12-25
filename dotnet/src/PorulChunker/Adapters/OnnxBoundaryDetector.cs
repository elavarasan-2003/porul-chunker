using System.Globalization;
using System.Text;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;
using PorulChunker.Core;

namespace PorulChunker.Adapters;

/// <summary>
/// CPU-optimized ONNX Runtime <see cref="IBoundaryDetector"/> using WordPiece
/// <see cref="BertTokenizer"/>, dynamic micro-batch padding, and hybrid heading scoring.
/// </summary>
public sealed class OnnxBoundaryDetector : IBoundaryDetector, IDisposable
{
    private readonly InferenceSession _session;
    private readonly BertTokenizer _tokenizer;
    private readonly bool _hasTokenTypeIds;
    private readonly int _maxSeqLen;
    private readonly int _maxUnitTokens;
    private readonly int _leftContextUnits;
    private readonly int _rightContextUnits;
    private readonly int _clsTokenId;
    private readonly int _sepTokenId;
    private readonly int _padTokenId;
    private readonly int _unkTokenId;
    private readonly int _maxBatchSize;
    private readonly bool _useStructuralHeadings;
    private bool _disposed;

    /// <summary>
    /// Recommended boundary threshold read from <c>porul_config.json</c> or <c>config.json</c>.
    /// </summary>
    public double OptimalThreshold { get; }

    /// <summary>
    /// Whether this detector loaded INT8 quantized weights.
    /// </summary>
    public bool Quantized { get; }

    private OnnxBoundaryDetector(
        InferenceSession session,
        BertTokenizer tokenizer,
        bool quantized,
        double optimalThreshold,
        int maxSeqLen,
        int maxUnitTokens,
        int leftContextUnits,
        int rightContextUnits,
        int clsTokenId,
        int sepTokenId,
        int padTokenId,
        int unkTokenId,
        int maxBatchSize,
        bool useStructuralHeadings)
    {
        _session = session;
        _tokenizer = tokenizer;
        _hasTokenTypeIds = session.InputMetadata.ContainsKey("token_type_ids");
        Quantized = quantized;
        OptimalThreshold = optimalThreshold;
        _maxSeqLen = maxSeqLen;
        _maxUnitTokens = maxUnitTokens;
        _leftContextUnits = leftContextUnits;
        _rightContextUnits = rightContextUnits;
        _clsTokenId = clsTokenId;
        _sepTokenId = sepTokenId;
        _padTokenId = padTokenId;
        _unkTokenId = unkTokenId;
        _maxBatchSize = maxBatchSize;
        _useStructuralHeadings = useStructuralHeadings;
    }

    /// <summary>
    /// Load an <see cref="OnnxBoundaryDetector"/> from a local model directory containing
    /// <c>model_int8.onnx</c> (or <c>model.onnx</c>), <c>vocab.txt</c>, and config JSON.
    /// </summary>
    public static OnnxBoundaryDetector FromLocalPath(
        string modelDir,
        bool quantized = true,
        int intraOpNumThreads = 2,
        int interOpNumThreads = 1,
        int maxBatchSize = 4,
        bool useStructuralHeadings = true)
    {
        if (string.IsNullOrWhiteSpace(modelDir) || !Directory.Exists(modelDir))
        {
            throw new DirectoryNotFoundException($"ONNX model directory does not exist: {modelDir}");
        }
        if (maxBatchSize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(maxBatchSize), "maxBatchSize must be positive.");
        }

        var config = ReadModelConfig(modelDir);
        var modelFilename = quantized
            ? config.Int8Filename ?? "model_int8.onnx"
            : config.Fp32Filename ?? "model.onnx";

        var modelPath = Path.Combine(modelDir, modelFilename);
        if (!File.Exists(modelPath))
        {
            throw new FileNotFoundException($"ONNX model file not found: {modelPath}", modelPath);
        }

        var vocabPath = Path.Combine(modelDir, "vocab.txt");
        if (!File.Exists(vocabPath))
        {
            throw new FileNotFoundException($"Tokenizer vocabulary file not found: {vocabPath}", vocabPath);
        }

        var tokenizer = BertTokenizer.Create(vocabPath, new BertOptions
        {
            LowerCaseBeforeTokenization = true
        });

        VerifySpecialTokens(tokenizer, config.ClsTokenId, config.SepTokenId, config.PadTokenId);

        using var sessionOptions = new SessionOptions
        {
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL,
            ExecutionMode = ExecutionMode.ORT_SEQUENTIAL,
            IntraOpNumThreads = intraOpNumThreads,
            InterOpNumThreads = interOpNumThreads
        };

        var session = new InferenceSession(modelPath, sessionOptions);
        var optimalThreshold = quantized
            ? (config.OptimalThresholdInt8 ?? config.OptimalThresholdFp32)
            : config.OptimalThresholdFp32;

        return new OnnxBoundaryDetector(
            session,
            tokenizer,
            quantized,
            optimalThreshold,
            config.MaxSeqLen,
            config.MaxUnitTokens,
            config.LeftContextUnits,
            config.RightContextUnits,
            config.ClsTokenId,
            config.SepTokenId,
            config.PadTokenId,
            config.UnkTokenId,
            maxBatchSize,
            useStructuralHeadings);
    }

    /// <summary>
    /// Download (or load from disk cache) an <see cref="OnnxBoundaryDetector"/> from Hugging Face Hub.
    /// </summary>
    public static async Task<OnnxBoundaryDetector> FromHuggingFaceAsync(
        string repoId = HuggingFaceModelDownloader.DefaultRepoId,
        bool quantized = true,
        string? cacheDirectory = null,
        int intraOpNumThreads = 2,
        int interOpNumThreads = 1,
        int maxBatchSize = 4,
        bool useStructuralHeadings = true,
        CancellationToken cancellationToken = default)
    {
        var downloader = new HuggingFaceModelDownloader();
        var modelDir = await downloader.EnsureModelDownloadedAsync(
            repoId,
            quantized,
            cacheDirectory,
            cancellationToken).ConfigureAwait(false);

        return FromLocalPath(
            modelDir,
            quantized,
            intraOpNumThreads,
            interOpNumThreads,
            maxBatchSize,
            useStructuralHeadings);
    }

    /// <inheritdoc />
    public IReadOnlyList<double> PredictBoundaries(IReadOnlyList<DocumentBlock> blocks)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(blocks);

        if (blocks.Count == 0)
        {
            return Array.Empty<double>();
        }
        if (blocks.Count == 1)
        {
            return new[] { 0.0 };
        }

        var texts = blocks.Select(static b => b.Content).ToArray();
        var windows = SlidingWindowPacker.PackInferenceWindows(
            texts,
            EncodeUnitWithoutSpecialTokens,
            _maxSeqLen,
            _leftContextUnits,
            _rightContextUnits,
            _maxUnitTokens,
            _clsTokenId,
            _sepTokenId,
            _unkTokenId);

        var probs = new double[blocks.Count];
        probs[0] = 0.0;

        for (var start = 0; start < windows.Count; start += _maxBatchSize)
        {
            var count = Math.Min(_maxBatchSize, windows.Count - start);
            var batchWindows = new PackedInferenceWindow[count];
            for (var i = 0; i < count; i++)
            {
                batchWindows[i] = windows[start + i];
            }

            var (flatInputIds, flatMask, seqWidth) = SlidingWindowPacker.PadWindowBatch(
                batchWindows,
                _padTokenId);

            var dims = new[] { count, seqWidth };
            var inputIdsTensor = new DenseTensor<long>(flatInputIds, dims);
            var maskTensor = new DenseTensor<long>(flatMask, dims);

            var inputs = new List<NamedOnnxValue>(3)
            {
                NamedOnnxValue.CreateFromTensor("input_ids", inputIdsTensor),
                NamedOnnxValue.CreateFromTensor("attention_mask", maskTensor)
            };

            if (_hasTokenTypeIds)
            {
                var tokenTypeIds = new long[count * seqWidth];
                inputs.Add(NamedOnnxValue.CreateFromTensor(
                    "token_type_ids",
                    new DenseTensor<long>(tokenTypeIds, dims)));
            }

            using var results = _session.Run(inputs);
            var logitsTensor = results[0].AsTensor<float>();

            for (var row = 0; row < count; row++)
            {
                var win = batchWindows[row];
                foreach (var (unitIdx, tokPos) in win.TargetTokenPositions)
                {
                    if (unitIdx == 0)
                    {
                        probs[0] = 0.0;
                    }
                    else
                    {
                        var logit0 = logitsTensor[row, tokPos, 0];
                        var logit1 = logitsTensor[row, tokPos, 1];
                        probs[unitIdx] = SlidingWindowPacker.SoftmaxProbPositive(logit0, logit1);
                    }
                }
            }
        }

        if (_useStructuralHeadings)
        {
            for (var i = 1; i < blocks.Count; i++)
            {
                if (blocks[i].BlockType == BlockType.Heading)
                {
                    probs[i] = 1.0;
                }
            }
        }

        probs[0] = 0.0;
        return probs;
    }

    private IReadOnlyList<int> EncodeUnitWithoutSpecialTokens(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return Array.Empty<int>();
        }

        // Match Hugging Face BertNormalizer (clean_text=true, handle_chinese_chars=true, lowercase=true)
        // + BertPreTokenizer (split on whitespace and ASCII/Unicode punctuation including <, >, _).
        var normalized = NormalizeBertText(text);
        if (normalized.Length == 0)
        {
            return Array.Empty<int>();
        }

        var result = new List<int>();
        var idx = 0;
        while (idx < normalized.Length)
        {
            var ch = normalized[idx];
            if (char.IsWhiteSpace(ch))
            {
                idx++;
                continue;
            }

            if (IsBertPunctuation(ch))
            {
                var puncIds = _tokenizer.EncodeToIds(
                    normalized.AsSpan(idx, 1),
                    addSpecialTokens: false,
                    considerPreTokenization: false,
                    considerNormalization: false);
                result.AddRange(puncIds);
                idx++;
                continue;
            }

            var start = idx;
            while (idx < normalized.Length
                   && !char.IsWhiteSpace(normalized[idx])
                   && !IsBertPunctuation(normalized[idx]))
            {
                idx++;
            }

            var wordIds = _tokenizer.EncodeToIds(
                normalized.AsSpan(start, idx - start),
                addSpecialTokens: false,
                considerPreTokenization: false,
                considerNormalization: false);
            result.AddRange(wordIds);
        }

        return result;
    }

    private static string NormalizeBertText(string text)
    {
        var sb = new StringBuilder(text.Length);
        foreach (var rune in text.EnumerateRunes())
        {
            var cp = rune.Value;
            if (cp == 0 || cp == 0xFFFD || IsBertControl(rune))
            {
                continue;
            }

            if (cp == '\t' || cp == '\n' || cp == '\r' || Rune.IsWhiteSpace(rune))
            {
                sb.Append(' ');
                continue;
            }

            if (IsChineseChar(cp))
            {
                sb.Append(' ');
                sb.Append(rune.ToString());
                sb.Append(' ');
                continue;
            }

            sb.Append(Rune.ToLowerInvariant(rune).ToString());
        }
        return sb.ToString();
    }

    private static bool IsBertControl(Rune rune)
    {
        if (rune.Value is '\t' or '\n' or '\r')
        {
            return false;
        }
        var cat = Rune.GetUnicodeCategory(rune);
        return cat is UnicodeCategory.Control or UnicodeCategory.Format;
    }

    private static bool IsBertPunctuation(char c)
    {
        int cp = c;
        if ((cp >= 33 && cp <= 47)
            || (cp >= 58 && cp <= 64)
            || (cp >= 91 && cp <= 96)
            || (cp >= 123 && cp <= 126))
        {
            return true;
        }
        return char.IsPunctuation(c);
    }

    private static bool IsChineseChar(int cp) =>
        (cp >= 0x4E00 && cp <= 0x9FFF)
        || (cp >= 0x3400 && cp <= 0x4DBF)
        || (cp >= 0x20000 && cp <= 0x2A6DF)
        || (cp >= 0x2A700 && cp <= 0x2B73F)
        || (cp >= 0x2B740 && cp <= 0x2B81F)
        || (cp >= 0x2B820 && cp <= 0x2CEAF)
        || (cp >= 0xF900 && cp <= 0xFAFF)
        || (cp >= 0x2F800 && cp <= 0x2FA1F);

    private static void VerifySpecialTokens(
        BertTokenizer tokenizer,
        int expectedClsId,
        int expectedSepId,
        int expectedPadId)
    {
        if (tokenizer.ClassificationTokenId != expectedClsId)
        {
            throw new InvalidOperationException(
                $"Tokenizer [CLS] ID ({tokenizer.ClassificationTokenId}) does not match expected {expectedClsId}.");
        }
        if (tokenizer.SeparatorTokenId != expectedSepId)
        {
            throw new InvalidOperationException(
                $"Tokenizer [SEP] ID ({tokenizer.SeparatorTokenId}) does not match expected {expectedSepId}.");
        }
        if (tokenizer.PaddingTokenId != expectedPadId)
        {
            throw new InvalidOperationException(
                $"Tokenizer [PAD] ID ({tokenizer.PaddingTokenId}) does not match expected {expectedPadId}.");
        }
    }

    private sealed record ParsedModelConfig(
        double OptimalThresholdFp32,
        double? OptimalThresholdInt8,
        int MaxSeqLen,
        int MaxUnitTokens,
        int LeftContextUnits,
        int RightContextUnits,
        int ClsTokenId,
        int SepTokenId,
        int PadTokenId,
        int UnkTokenId,
        string? Fp32Filename,
        string? Int8Filename);

    private static ParsedModelConfig ReadModelConfig(string modelDir)
    {
        var configPath = Path.Combine(modelDir, "porul_config.json");
        if (!File.Exists(configPath))
        {
            configPath = Path.Combine(modelDir, "config.json");
        }

        if (!File.Exists(configPath))
        {
            return new ParsedModelConfig(
                0.55,
                null,
                SlidingWindowPacker.DefaultMaxSeqLen,
                SlidingWindowPacker.DefaultMaxUnitTokens,
                SlidingWindowPacker.DefaultLeftContextUnits,
                SlidingWindowPacker.DefaultRightContextUnits,
                SlidingWindowPacker.DefaultClsTokenId,
                SlidingWindowPacker.DefaultSepTokenId,
                SlidingWindowPacker.DefaultPadTokenId,
                SlidingWindowPacker.DefaultUnkTokenId,
                null,
                null);
        }

        using var doc = JsonDocument.Parse(File.ReadAllText(configPath));
        var root = doc.RootElement;

        static int GetInt(JsonElement el, string prop, int fallback) =>
            el.TryGetProperty(prop, out var val) && val.ValueKind == JsonValueKind.Number
                ? val.GetInt32()
                : fallback;

        static double? GetDouble(JsonElement el, string prop) =>
            el.TryGetProperty(prop, out var val) && val.ValueKind == JsonValueKind.Number
                ? val.GetDouble()
                : null;

        static string? GetString(JsonElement el, string prop) =>
            el.TryGetProperty(prop, out var val) && val.ValueKind == JsonValueKind.String
                ? val.GetString()
                : null;

        return new ParsedModelConfig(
            GetDouble(root, "optimal_threshold") ?? 0.55,
            GetDouble(root, "optimal_threshold_int8"),
            GetInt(root, "max_seq_len", SlidingWindowPacker.DefaultMaxSeqLen),
            GetInt(root, "max_unit_tokens", SlidingWindowPacker.DefaultMaxUnitTokens),
            GetInt(root, "left_context_units", SlidingWindowPacker.DefaultLeftContextUnits),
            GetInt(root, "right_context_units", SlidingWindowPacker.DefaultRightContextUnits),
            GetInt(root, "cls_token_id", SlidingWindowPacker.DefaultClsTokenId),
            GetInt(root, "sep_token_id", SlidingWindowPacker.DefaultSepTokenId),
            GetInt(root, "pad_token_id", SlidingWindowPacker.DefaultPadTokenId),
            GetInt(root, "unk_token_id", SlidingWindowPacker.DefaultUnkTokenId),
            GetString(root, "onnx_fp32_filename"),
            GetString(root, "onnx_int8_filename"));
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        _session.Dispose();
    }
}
