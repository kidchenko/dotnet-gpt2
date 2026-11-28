using System.Numerics.Tensors;

namespace NoMagic;

public sealed partial class Gpt2
{
    /// <summary>
    /// The dot product: multiply pairwise, add it all up. ~99% of GPT-2's time is spent right here.
    /// This is the readable version. Dot (below) does exactly the same with SIMD.
    /// </summary>
    public static float DotLoop(float[] a, float[] b)
    {
        float sum = 0;
        for (int i = 0; i < a.Length; i++)
            sum += a[i] * b[i];
        return sum;
    }

    /// <summary>Same as DotLoop, using the CPU's vector instructions (4 to 8 times faster).</summary>
    public static float Dot(float[] a, float[] b) => TensorPrimitives.Dot(a, b);

    /// <summary>A linear layer for one token: output[j] = bias[j] + (row j of W) · x.</summary>
    private static float[] Linear(float[] x, LinearWeights layer)
    {
        var output = new float[layer.W.Length];
        for (int j = 0; j < output.Length; j++)
            output[j] = layer.Bias[j] + Dot(layer.W[j], x);
        return output;
    }

    /// <summary>
    /// The same linear layer for every token, in parallel. Every (token, output row) pair is independent,
    /// so the work is cut into slices of 64 rows and shared across the CPU cores. That keeps every core busy
    /// even for a single token, which is all a KV-cached step has.
    /// </summary>
    private static float[][] Linear(float[][] x, LinearWeights layer)
    {
        const int Slice = 64;
        int rows = layer.W.Length, slices = (rows + Slice - 1) / Slice;
        var output = NewMatrix(x.Length, rows);
        Parallel.For(0, x.Length * slices, n =>
        {
            int t = n / slices, first = n % slices * Slice;
            for (int j = first; j < Math.Min(first + Slice, rows); j++)
                output[t][j] = layer.Bias[j] + Dot(layer.W[j], x[t]); // the same sum as Linear above
        });
        return output;
    }

    /// <summary>Residual connection: add the block's output on top of what was already there.</summary>
    private static float[][] Add(float[][] x, float[][] delta)
    {
        for (int t = 0; t < x.Length; t++)
            for (int i = 0; i < x[t].Length; i++)
                x[t][i] += delta[t][i];
        return x;
    }

    /// <summary>Turns any list of scores into probabilities that are positive and add up to 1.</summary>
    public static float[] Softmax(float[] scores)
    {
        float max = scores.Max(); // subtract the max so Exp never overflows
        var exps = scores.Select(s => MathF.Exp(s - max)).ToArray();
        float total = exps.Sum();
        return exps.Select(e => e / total).ToArray();
    }

    private static float[][] NewMatrix(int rows, int cols)
    {
        var m = new float[rows][];
        for (int r = 0; r < rows; r++) m[r] = new float[cols];
        return m;
    }
}
