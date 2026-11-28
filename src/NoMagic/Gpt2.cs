namespace NoMagic;

/// <summary>
/// GPT-2 small. The whole model is one function: tokens in, a score for every possible next token out.
/// </summary>
public sealed partial class Gpt2
{
    public Gpt2Config Config { get; }

    private readonly float[][] tokenEmbeddings;    // 768 numbers per token:    [50,257][768] ("wte" in the file)
    private readonly float[][] positionEmbeddings; // 768 numbers per position: [1,024][768]  ("wpe" in the file)
    private readonly BlockWeights[] blocks;        // 12 transformer blocks
    private readonly NormWeights finalNorm;        // the final LayerNorm      ("ln_f" in the file)

    /// <summary>
    /// The whole forward pass: embed → 12 blocks → final LayerNorm → a score for every next token.
    /// </summary>
    public float[] Forward(int[] tokens)
    {
        var x = Embed(tokens);                                               // token + position vectors
        foreach (var block in blocks)                                        // 12 times
        {
            x = Add(x, Attention(LayerNorm(x, block.AttentionNorm), block)); // tokens talk
            x = Add(x, Mlp(LayerNorm(x, block.MlpNorm), block));             // each token thinks
        }
        x = LayerNorm(x, finalNorm);
        return Logits(x[^1]);                                                // weight tying
    }

    /// <summary>
    /// Each token becomes 768 numbers: what the token is + where it sits.
    /// <paramref name="firstPosition"/> is 0, except when a KV cache already holds the tokens before these.
    /// </summary>
    private float[][] Embed(int[] tokens, int firstPosition = 0)
    {
        var x = new float[tokens.Length][];
        for (int t = 0; t < tokens.Length; t++)
        {
            x[t] = new float[Config.EmbeddingSize];
            for (int i = 0; i < x[t].Length; i++)
                x[t][i] = tokenEmbeddings[tokens[t]][i] + positionEmbeddings[firstPosition + t][i]; // what + where
        }
        return x;
    }

    /// <summary>
    /// Score every word in the vocabulary: how similar is the final hidden state to that word's embedding?
    /// GPT-2 reuses the token embeddings here ("weight tying"), so there's no separate output matrix.
    /// </summary>
    private float[] Logits(float[] hidden)
    {
        var logits = new float[tokenEmbeddings.Length];
        Parallel.For(0, tokenEmbeddings.Length, token =>          // a for loop, shared across the CPU cores
            logits[token] = Dot(hidden, tokenEmbeddings[token]));
        return logits;
    }

    /// <summary>The parameters, layer by layer, after loading (see Gpt2.Load.cs).</summary>
    public long ParameterCount =>
        Count(tokenEmbeddings) + Count(positionEmbeddings) + finalNorm.Scale.Length * 2 + blocks.Sum(b => b.ParameterCount);

    private static long Count(float[][] m) => (long)m.Length * m[0].Length;
}
