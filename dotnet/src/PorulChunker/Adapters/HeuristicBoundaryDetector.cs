using PorulChunker.Core;

namespace PorulChunker.Adapters;

/// <summary>
/// Fast rule-based <see cref="IBoundaryDetector"/> splitting on heading and section transitions.
/// </summary>
public sealed class HeuristicBoundaryDetector : IBoundaryDetector
{
    private readonly double _headingScore;
    private readonly double _sectionShiftScore;
    private readonly double _blockTransitionScore;
    private readonly double _continuationScore;

    /// <summary>
    /// Initialize a new <see cref="HeuristicBoundaryDetector"/> with configurable boundary scores.
    /// </summary>
    public HeuristicBoundaryDetector(
        double headingScore = 1.0,
        double sectionShiftScore = 0.9,
        double blockTransitionScore = 0.25,
        double continuationScore = 0.1)
    {
        _headingScore = ValidateProbability(nameof(headingScore), headingScore);
        _sectionShiftScore = ValidateProbability(nameof(sectionShiftScore), sectionShiftScore);
        _blockTransitionScore = ValidateProbability(nameof(blockTransitionScore), blockTransitionScore);
        _continuationScore = ValidateProbability(nameof(continuationScore), continuationScore);
    }

    /// <inheritdoc />
    public IReadOnlyList<double> PredictBoundaries(IReadOnlyList<DocumentBlock> blocks)
    {
        ArgumentNullException.ThrowIfNull(blocks);
        if (blocks.Count == 0)
        {
            return Array.Empty<double>();
        }

        var probabilities = new double[blocks.Count];
        probabilities[0] = 0.0;

        for (var i = 1; i < blocks.Count; i++)
        {
            var prev = blocks[i - 1];
            var curr = blocks[i];

            double score;
            if (curr.BlockType == BlockType.Heading)
            {
                score = _headingScore;
            }
            else if (prev.BlockType == BlockType.Heading)
            {
                score = 0.0;
            }
            else if (!curr.HeadingPath.SequenceEqual(prev.HeadingPath))
            {
                score = _sectionShiftScore;
            }
            else if (prev.BlockType is BlockType.Code or BlockType.Table
                     || curr.BlockType is BlockType.Code or BlockType.Table)
            {
                score = _blockTransitionScore;
            }
            else
            {
                score = _continuationScore;
            }

            probabilities[i] = Math.Clamp(score, 0.0, 1.0);
        }

        return probabilities;
    }

    private static double ValidateProbability(string name, double value)
    {
        if (double.IsNaN(value) || value < 0.0 || value > 1.0)
        {
            throw new ArgumentOutOfRangeException(name, $"{name} must be within [0.0, 1.0], got {value}.");
        }
        return value;
    }
}
