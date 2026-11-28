namespace NoMagic;

/// <summary>The shape of a GPT-2 model. Every number here is fixed by the weights file.</summary>
public sealed record Gpt2Config
{
    public int VocabSize { get; init; } = 50_257;   // how many different tokens exist
    public int ContextLength { get; init; } = 1_024; // how many tokens the model can see at once
    public int EmbeddingSize { get; init; } = 768;  // how many numbers describe one token
    public int Layers { get; init; } = 12;          // how many transformer blocks are stacked
    public int Heads { get; init; } = 12;           // attention heads per block

    public int HeadSize => EmbeddingSize / Heads;   // 768 / 12 = 64 numbers per head
    public int MlpSize => 4 * EmbeddingSize;        // the MLP widens to 3,072 and back

    public static Gpt2Config Small { get; } = new();                                                  // 124M
    public static Gpt2Config Medium { get; } = new() { EmbeddingSize = 1_024, Layers = 24, Heads = 16 }; // 355M

    /// <summary>
    /// Bigger GPT-2s are the same code with bigger numbers, so we read the size from the file:
    /// "wte.weight" is [vocab, embedding size], and we count the "h.N." blocks.
    /// The head count isn't stored anywhere, but every GPT-2 size uses heads of 64 numbers.
    /// </summary>
    public static Gpt2Config From(SafeTensors file)
    {
        int[] tokenShape = file.Tensors["wte.weight"].Shape;
        int[] positionShape = file.Tensors["wpe.weight"].Shape;
        int layers = 0;
        while (file.Tensors.ContainsKey($"h.{layers}.ln_1.weight")) layers++;

        return new Gpt2Config
        {
            VocabSize = tokenShape[0],
            ContextLength = positionShape[0],
            EmbeddingSize = tokenShape[1],
            Layers = layers,
            Heads = tokenShape[1] / 64,
        };
    }
}
