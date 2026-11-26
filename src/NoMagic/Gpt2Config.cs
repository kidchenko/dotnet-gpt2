namespace NoMagic;

/// <summary>GPT-2 small (124M parameters). Every number here is fixed by the weights file.</summary>
public sealed record Gpt2Config
{
    public int VocabSize { get; init; } = 50_257;   // how many different tokens exist
    public int ContextLength { get; init; } = 1_024; // how many tokens the model can see at once
    public int EmbeddingSize { get; init; } = 768;  // how many numbers describe one token
    public int Layers { get; init; } = 12;          // how many transformer blocks are stacked
    public int Heads { get; init; } = 12;           // attention heads per block

    public int HeadSize => EmbeddingSize / Heads;   // 768 / 12 = 64 numbers per head
    public int MlpSize => 4 * EmbeddingSize;        // the MLP widens to 3,072 and back

    public static Gpt2Config Small { get; } = new();
}
