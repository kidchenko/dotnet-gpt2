namespace NoMagic;

/// <summary>A linear layer: W is stored as [out][in], so each output is one dot product with a row.</summary>
public sealed record LinearWeights(float[][] W, float[] Bias);

/// <summary>LayerNorm's learned Scale and Shift (papers call them gamma and beta).</summary>
public sealed record NormWeights(float[] Scale, float[] Shift);

public sealed record BlockWeights(
    int Layer,
    NormWeights AttentionNorm, LinearWeights Query, LinearWeights Key, LinearWeights Value, LinearWeights AttentionOut,
    NormWeights MlpNorm, LinearWeights MlpUp, LinearWeights MlpDown)
{
    public long ParameterCount =>
        new[] { Query, Key, Value, AttentionOut, MlpUp, MlpDown }.Sum(l => (long)l.W.Length * l.W[0].Length + l.Bias.Length)
        + 2 * (AttentionNorm.Scale.Length + MlpNorm.Scale.Length);
}

public sealed partial class Gpt2
{
    private Gpt2(Gpt2Config config, float[][] tokenEmbeddings, float[][] positionEmbeddings, BlockWeights[] blocks, NormWeights finalNorm)
    {
        (Config, this.tokenEmbeddings, this.positionEmbeddings, this.blocks, this.finalNorm) =
            (config, tokenEmbeddings, positionEmbeddings, blocks, finalNorm);
    }

    public static Gpt2 Load(WeightsFolder weights, BreakIt breaks = BreakIt.None) => Load(weights.Model, breaks);

    /// <param name="breaks">"Break it" switches, applied to the weights as they load (see Gpt2.BreakIt.cs).</param>
    public static Gpt2 Load(string safetensorsPath, BreakIt breaks = BreakIt.None)
    {
        var file = SafeTensors.Open(safetensorsPath);
        var config = Gpt2Config.From(file); // small or medium: the file tells us which

        // Trap: names have no "transformer." prefix in this file: "wte.weight", "h.0.ln_1.weight", ...
        var blocks = new BlockWeights[config.Layers];
        for (int i = 0; i < config.Layers; i++)
        {
            string prefix = $"h.{i}.";
            var (q, k, v) = SplitQkv(file, prefix + "attn.c_attn", config.EmbeddingSize);
            blocks[i] = new BlockWeights(i,
                Norm(file, prefix + "ln_1"), q, k, v, Conv1D(file, prefix + "attn.c_proj"),   // ln_1 = AttentionNorm
                Norm(file, prefix + "ln_2"), Conv1D(file, prefix + "mlp.c_fc"), Conv1D(file, prefix + "mlp.c_proj")); // ln_2 = MlpNorm
        }

        var model = new Gpt2(config,
            tokenEmbeddings: file.ReadMatrix("wte.weight"),    // wte = "word token embeddings"
            positionEmbeddings: file.ReadMatrix("wpe.weight"), // wpe = "word position embeddings"
            blocks: blocks,
            finalNorm: Norm(file, "ln_f"));
        model.ApplyBreaks(breaks);
        return model;
    }

    /// <summary>
    /// Trap: GPT-2 was written with "Conv1D" layers that store weights as [in, out].
    /// We flip them to [out][in] so every output is a plain dot product with one row.
    /// </summary>
    private static LinearWeights Conv1D(SafeTensors file, string name) =>
        new(Transpose(file.ReadMatrix(name + ".weight")), file.Read(name + ".bias"));

    /// <summary>
    /// Trap: Q, K and V are packed side by side in one [768, 2304] matrix.
    /// After flipping it, rows 0 to 767 are Q, 768 to 1535 are K, and 1536 to 2303 are V.
    /// </summary>
    private static (LinearWeights Q, LinearWeights K, LinearWeights V) SplitQkv(SafeTensors file, string name, int size)
    {
        var packed = Conv1D(file, name);
        LinearWeights Part(int i) => new(packed.W[(i * size)..((i + 1) * size)], packed.Bias[(i * size)..((i + 1) * size)]);
        return (Part(0), Part(1), Part(2));
    }

    private static NormWeights Norm(SafeTensors file, string name) =>
        new(file.Read(name + ".weight"), file.Read(name + ".bias"));

    private static float[][] Transpose(float[][] m)
    {
        var result = NewMatrix(m[0].Length, m.Length);
        for (int r = 0; r < m.Length; r++)
            for (int c = 0; c < m[0].Length; c++)
                result[c][r] = m[r][c];
        return result;
    }
}
