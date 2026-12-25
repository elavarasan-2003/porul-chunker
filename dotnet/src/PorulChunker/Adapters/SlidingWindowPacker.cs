namespace PorulChunker.Adapters;

/// <summary>
/// Represents a single packed sliding window for ONNX boundary classification.
/// </summary>
internal sealed record PackedInferenceWindow(
    int WindowIndex,
    int[] InputIds,
    long[] AttentionMask,
    int[] TargetUnitIndices,
    (int UnitIndex, int TokenPosition)[] TargetTokenPositions);

/// <summary>
/// Pure C# port of Python <c>_windowing.py</c>: head+tail unit truncation, overlapping
/// sliding-window packing, dynamic batch padding, and probability reconstruction.
/// </summary>
internal static class SlidingWindowPacker
{
    public const int DefaultMaxSeqLen = 512;
    public const int DefaultLeftContextUnits = 2;
    public const int DefaultRightContextUnits = 2;
    public const int DefaultMaxUnitTokens = 96;
    public const int DefaultClsTokenId = 101;
    public const int DefaultSepTokenId = 102;
    public const int DefaultPadTokenId = 0;
    public const int DefaultUnkTokenId = 100;

    public static int[] TruncateUnitTokens(IReadOnlyList<int> tokenIds, int maxUnitTokens)
    {
        if (maxUnitTokens <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(maxUnitTokens), "maxUnitTokens must be positive.");
        }
        if (tokenIds.Count <= maxUnitTokens)
        {
            return tokenIds as int[] ?? tokenIds.ToArray();
        }
        if (maxUnitTokens == 1)
        {
            return new[] { tokenIds[0] };
        }

        var headLen = (maxUnitTokens + 1) / 2;
        var tailLen = maxUnitTokens - headLen;
        var result = new int[maxUnitTokens];
        for (var i = 0; i < headLen; i++)
        {
            result[i] = tokenIds[i];
        }
        var tailStart = tokenIds.Count - tailLen;
        for (var i = 0; i < tailLen; i++)
        {
            result[headLen + i] = tokenIds[tailStart + i];
        }
        return result;
    }

    public static IReadOnlyList<PackedInferenceWindow> PackInferenceWindows(
        IReadOnlyList<string> texts,
        Func<string, IReadOnlyList<int>> tokenizeFn,
        int maxSeqLen = DefaultMaxSeqLen,
        int leftContextUnits = DefaultLeftContextUnits,
        int rightContextUnits = DefaultRightContextUnits,
        int maxUnitTokens = DefaultMaxUnitTokens,
        int clsTokenId = DefaultClsTokenId,
        int sepTokenId = DefaultSepTokenId,
        int unkTokenId = DefaultUnkTokenId)
    {
        if (texts.Count == 0)
        {
            return Array.Empty<PackedInferenceWindow>();
        }
        if (maxSeqLen < 3)
        {
            throw new ArgumentOutOfRangeException(nameof(maxSeqLen), "maxSeqLen must be >= 3.");
        }
        if (leftContextUnits < 0 || rightContextUnits < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(leftContextUnits), "Context counts must be >= 0.");
        }

        var maxBodyTokens = maxSeqLen - 2;
        var effectiveUnitCap = Math.Min(maxUnitTokens, maxBodyTokens);
        if (effectiveUnitCap <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(maxUnitTokens), "maxUnitTokens must be positive.");
        }

        var tokenizedUnits = new int[texts.Count][];
        var prefixLengths = new int[texts.Count + 1];

        for (var i = 0; i < texts.Count; i++)
        {
            var raw = tokenizeFn(texts[i]);
            var capped = TruncateUnitTokens(raw, effectiveUnitCap);
            if (capped.Length == 0)
            {
                capped = new[] { unkTokenId };
            }
            tokenizedUnits[i] = capped;
            prefixLengths[i + 1] = prefixLengths[i] + capped.Length;
        }

        int SpanTokenCount(int startIdx, int endIdx) => prefixLengths[endIdx] - prefixLengths[startIdx];

        var numUnits = tokenizedUnits.Length;
        var windows = new List<PackedInferenceWindow>();
        var targetStart = 0;

        while (targetStart < numUnits)
        {
            var leftStart = Math.Max(0, targetStart - leftContextUnits);
            while (leftStart < targetStart && SpanTokenCount(leftStart, targetStart + 1) > maxBodyTokens)
            {
                leftStart++;
            }

            var targetEnd = targetStart + 1;
            while (targetEnd < numUnits)
            {
                var candEnd = targetEnd + 1;
                var candRightEnd = Math.Min(numUnits, candEnd + rightContextUnits);
                if (SpanTokenCount(leftStart, candRightEnd) <= maxBodyTokens)
                {
                    targetEnd = candEnd;
                }
                else
                {
                    break;
                }
            }

            var rightEnd = targetEnd;
            var maxRight = Math.Min(numUnits, targetEnd + rightContextUnits);
            while (rightEnd < maxRight && SpanTokenCount(leftStart, rightEnd + 1) <= maxBodyTokens)
            {
                rightEnd++;
            }

            var inputIds = new List<int> { clsTokenId };
            var targetPositions = new List<(int UnitIndex, int TokenPosition)>();

            for (var unitIdx = leftStart; unitIdx < rightEnd; unitIdx++)
            {
                var toks = tokenizedUnits[unitIdx];
                var startPos = inputIds.Count;
                inputIds.AddRange(toks);
                if (unitIdx >= targetStart && unitIdx < targetEnd)
                {
                    targetPositions.Add((unitIdx, startPos));
                }
            }

            inputIds.Add(sepTokenId);
            var attentionMask = new long[inputIds.Count];
            Array.Fill(attentionMask, 1L);

            var targetUnits = Enumerable.Range(targetStart, targetEnd - targetStart).ToArray();
            windows.Add(new PackedInferenceWindow(
                windows.Count,
                inputIds.ToArray(),
                attentionMask,
                targetUnits,
                targetPositions.ToArray()));

            targetStart = targetEnd;
        }

        return windows;
    }

    public static (long[] InputIds, long[] AttentionMask, int MaxLen) PadWindowBatch(
        IReadOnlyList<PackedInferenceWindow> windows,
        int padTokenId = DefaultPadTokenId)
    {
        var maxLen = 0;
        for (var i = 0; i < windows.Count; i++)
        {
            if (windows[i].InputIds.Length > maxLen)
            {
                maxLen = windows[i].InputIds.Length;
            }
        }

        var batchSize = windows.Count;
        var flatInputIds = new long[batchSize * maxLen];
        var flatMask = new long[batchSize * maxLen];

        if (padTokenId != 0)
        {
            Array.Fill(flatInputIds, padTokenId);
        }

        for (var row = 0; row < batchSize; row++)
        {
            var win = windows[row];
            var rowOffset = row * maxLen;
            for (var col = 0; col < win.InputIds.Length; col++)
            {
                flatInputIds[rowOffset + col] = win.InputIds[col];
                flatMask[rowOffset + col] = win.AttentionMask[col];
            }
        }

        return (flatInputIds, flatMask, maxLen);
    }

    public static double SoftmaxProbPositive(float logit0, float logit1)
    {
        var maxLogit = logit0 >= logit1 ? logit0 : logit1;
        var exp0 = Math.Exp(logit0 - maxLogit);
        var exp1 = Math.Exp(logit1 - maxLogit);
        var prob = exp1 / (exp0 + exp1);
        return Math.Clamp(prob, 0.0, 1.0);
    }
}
