namespace NoMagic;

/// <summary>
/// GPT-2 small. The whole model is one function: tokens in, a score for every possible next token out.
/// </summary>
public sealed partial class Gpt2
{
    public Gpt2Config Config { get; }

    private readonly float[][] _wte;        // token embeddings:    [50,257][768]
    private readonly float[][] _wpe;        // position embeddings: [1,024][768]
    private readonly BlockWeights[] _blocks; // 12 transformer blocks
    private readonly NormWeights _lnF;       // the final LayerNorm

    /// <summary>
    /// The forward pass: embed → 12 blocks → final LayerNorm → logits for the next token.
    /// </summary>
    public float[] Forward(int[] tokens)
    {
        float[][] x = Embed(tokens);
        foreach (var block in _blocks)
        {
            x = Add(x, Attention(LayerNorm(x, block.Ln1), block)); // tokens talk to each other
            x = Add(x, Mlp(LayerNorm(x, block.Ln2), block));       // each token thinks alone
        }

        x = LayerNorm(x, _lnF);
        return Logits(x[^1]); // only the last position predicts the next token
    }

    /// <summary>Each token becomes 768 numbers: what the token is + where it sits.</summary>
    private float[][] Embed(int[] tokens)
    {
        var x = new float[tokens.Length][];
        for (int t = 0; t < tokens.Length; t++)
        {
            x[t] = new float[Config.EmbeddingSize];
            for (int i = 0; i < x[t].Length; i++)
                x[t][i] = _wte[tokens[t]][i] + _wpe[t][i]; // what the token is + where it sits
        }
        return x;
    }

    /// <summary>
    /// Score every word in the vocabulary: how similar is the final hidden state to that word's embedding?
    /// GPT-2 reuses wte here ("weight tying"), so there's no separate output matrix.
    /// </summary>
    private float[] Logits(float[] hidden)
    {
        var logits = new float[_wte.Length];
        for (int token = 0; token < _wte.Length; token++)
            logits[token] = Dot(hidden, _wte[token]);
        return logits;
    }

    /// <summary>The parameters, layer by layer, after loading (see Gpt2.Load.cs).</summary>
    public long ParameterCount =>
        Count(_wte) + Count(_wpe) + _lnF.Gamma.Length * 2 + _blocks.Sum(b => b.ParameterCount);

    private static long Count(float[][] m) => (long)m.Length * m[0].Length;
}
