namespace NoMagic;

/// <summary>Demo extra: read-only looks at the two embedding tables, for the visualizer's Embeddings page.</summary>
public sealed partial class Gpt2
{
    /// <summary>The 768 numbers that stand for this token. Read-only, so a page can't change the model.</summary>
    public ReadOnlySpan<float> TokenEmbedding(int token) => tokenEmbeddings[token];

    /// <summary>The 768 numbers that stand for this position in the text.</summary>
    public ReadOnlySpan<float> PositionEmbedding(int position) => positionEmbeddings[position];
}
