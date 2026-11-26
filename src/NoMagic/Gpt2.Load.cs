namespace NoMagic;

/// <summary>A linear layer: W is stored as [out][in], so each output is one dot product with a row.</summary>
public sealed record LinearWeights(float[][] W, float[] Bias);

/// <summary>LayerNorm's learned scale (gamma) and shift (beta).</summary>
public sealed record NormWeights(float[] Gamma, float[] Beta);

public sealed record BlockWeights(
    int Layer,
    NormWeights Ln1, LinearWeights Query, LinearWeights Key, LinearWeights Value, LinearWeights AttentionOut,
    NormWeights Ln2, LinearWeights MlpUp, LinearWeights MlpDown)
{
    public long ParameterCount =>
        new[] { Query, Key, Value, AttentionOut, MlpUp, MlpDown }.Sum(l => (long)l.W.Length * l.W[0].Length + l.Bias.Length)
        + 2 * (Ln1.Gamma.Length + Ln2.Gamma.Length);
}

public sealed partial class Gpt2
{
    private Gpt2(Gpt2Config config, float[][] wte, float[][] wpe, BlockWeights[] blocks, NormWeights lnF)
    {
        (Config, this.wte, this.wpe, this.blocks, this.lnF) = (config, wte, wpe, blocks, lnF);
    }

    public static Gpt2 Load(WeightsFolder weights, BreakIt breaks = BreakIt.None) => Load(weights.Model, breaks);

    /// <param name="breaks">"Break it" switches, applied to the weights as they load (see Gpt2.BreakIt.cs).</param>
    public static Gpt2 Load(string safetensorsPath, BreakIt breaks = BreakIt.None)
    {
        var file = SafeTensors.Open(safetensorsPath);
        var config = Gpt2Config.Small;

        // Trap: names have no "transformer." prefix in this file: "wte.weight", "h.0.ln_1.weight", ...
        var blocks = new BlockWeights[config.Layers];
        for (int i = 0; i < config.Layers; i++)
        {
            string p = $"h.{i}.";
            var (q, k, v) = SplitQkv(file, p + "attn.c_attn", config.EmbeddingSize);
            blocks[i] = new BlockWeights(i,
                Norm(file, p + "ln_1"), q, k, v, Conv1D(file, p + "attn.c_proj"),
                Norm(file, p + "ln_2"), Conv1D(file, p + "mlp.c_fc"), Conv1D(file, p + "mlp.c_proj"));
        }

        var model = new Gpt2(config, file.ReadMatrix("wte.weight"), file.ReadMatrix("wpe.weight"), blocks, Norm(file, "ln_f"));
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
    /// After flipping it, rows 0–767 are Q, 768–1535 are K, 1536–2303 are V.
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
