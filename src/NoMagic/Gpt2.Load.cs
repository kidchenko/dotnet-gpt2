namespace NoMagic;

/// <summary>A linear layer: W is stored as [out][in], so each output is one dot product with a row.</summary>
public sealed record LinearWeights(float[][] W, float[] Bias);

/// <summary>LayerNorm's learned scale (gamma) and shift (beta).</summary>
public sealed record NormWeights(float[] Gamma, float[] Beta);

public sealed record BlockWeights(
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
        (Config, _wte, _wpe, _blocks, _lnF) = (config, wte, wpe, blocks, lnF);
    }

    public static Gpt2 Load(WeightsFolder weights, bool randomWeights = false) => Load(weights.Model, randomWeights);

    public static Gpt2 Load(string safetensorsPath, bool randomWeights = false)
    {
        var file = SafeTensors.Open(safetensorsPath);
        var config = Gpt2Config.Small;

        // Trap: names have no "transformer." prefix in this file: "wte.weight", "h.0.ln_1.weight", ...
        var blocks = new BlockWeights[config.Layers];
        for (int i = 0; i < config.Layers; i++)
        {
            string p = $"h.{i}.";
            var (q, k, v) = SplitQkv(file, p + "attn.c_attn", config.EmbeddingSize);
            blocks[i] = new BlockWeights(
                Norm(file, p + "ln_1"), q, k, v, Conv1D(file, p + "attn.c_proj"),
                Norm(file, p + "ln_2"), Conv1D(file, p + "mlp.c_fc"), Conv1D(file, p + "mlp.c_proj"));
        }

        var model = new Gpt2(config, file.ReadMatrix("wte.weight"), file.ReadMatrix("wpe.weight"), blocks, Norm(file, "ln_f"));
        if (randomWeights) model.Randomize(seed: 42);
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

    /// <summary>Break it: replace every learned number with noise of a similar size. Same code, no knowledge.</summary>
    private void Randomize(int seed)
    {
        var rng = new Random(seed);
        void Fill(float[] a) { for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * 0.04f; }
        void FillAll(float[][] m) { foreach (var row in m) Fill(row); }

        FillAll(_wte);
        FillAll(_wpe);
        foreach (var b in _blocks)
            foreach (var layer in new[] { b.Query, b.Key, b.Value, b.AttentionOut, b.MlpUp, b.MlpDown })
            {
                FillAll(layer.W);
                Fill(layer.Bias);
            }
        // LayerNorm gamma/beta stay at their trained values so the numbers don't blow up;
        // the model still knows nothing about language.
    }
}
