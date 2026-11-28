namespace NoMagic;

public sealed partial class Gpt2
{
    /// <summary>
    /// The MLP: widen each token to 3,072 numbers, bend them with GELU, squeeze back to 768.
    /// This is where most of GPT-2's "knowledge" is stored.
    /// </summary>
    private static float[][] Mlp(float[][] x, BlockWeights block)
    {
        var hidden = Linear(x, block.MlpUp);           // 768 → 3072
        foreach (var row in hidden)
            for (int i = 0; i < row.Length; i++)
                row[i] = Gelu(row[i]);
        return Linear(hidden, block.MlpDown);           // 3072 → 768
    }

    /// <summary>GELU, tanh approximation: like ReLU, but smooth around zero.</summary>
    private static float Gelu(float x) =>
        0.5f * x * (1f + MathF.Tanh(MathF.Sqrt(2f / MathF.PI) * (x + 0.044715f * x * x * x)));

    /// <summary>
    /// LayerNorm: shift each token's 768 numbers to mean 0 and spread 1,
    /// then stretch and move them with the learned Scale and Shift.
    /// </summary>
    private static float[][] LayerNorm(float[][] x, NormWeights norm)
    {
        var result = new float[x.Length][];
        for (int t = 0; t < x.Length; t++)
        {
            float mean = x[t].Average();
            float variance = x[t].Select(v => (v - mean) * (v - mean)).Average();
            float invStd = 1f / MathF.Sqrt(variance + 1e-5f);

            result[t] = new float[x[t].Length];
            for (int i = 0; i < x[t].Length; i++)
                result[t][i] = (x[t][i] - mean) * invStd * norm.Scale[i] + norm.Shift[i];
        }
        return result;
    }
}
