namespace NoMagic;

public sealed partial class Gpt2
{
    /// <summary>
    /// Single-head attention for the token at position t.
    /// Q = "what am I looking for?", K = "what do I contain?", V = "what do I hand over?".
    /// </summary>
    private float[] AttendAt(int t, float[][] Q, float[][] K, float[][] V)
    {
        float[] weights = AttentionWeights(t, Q, K);
        var result = new float[V[0].Length];
        for (int j = 0; j <= t; j++)              // causal: only look at the past and yourself
            for (int d = 0; d < result.Length; d++)
                result[d] += weights[j] * V[j][d]; // a weighted blend of the values
        return result;
    }

    /// <summary>How much token t looks at each earlier token j: softmax(Q·K / √64).</summary>
    private float[] AttentionWeights(int t, float[][] Q, float[][] K)
    {
        var scores = new float[t + 1];
        float scale = MathF.Sqrt(Q[t].Length);     // √64 = 8 keeps the scores from exploding
        for (int j = 0; j <= t; j++)
            scores[j] = Dot(Q[t], K[j]) / scale;

        if (Break.HasFlag(BreakIt.SelfOnly))       // break it: look only at yourself
            for (int j = 0; j < t; j++) scores[j] = float.NegativeInfinity;

        return Softmax(scores);
    }

    /// <summary>
    /// Multi-head attention: 12 heads of 64 numbers each look for different things,
    /// then their answers are glued back to 768 and mixed by an output projection.
    /// </summary>
    private float[][] Attention(float[][] x, BlockWeights block, int layer)
    {
        float[][] q = Linear(x, block.Query), k = Linear(x, block.Key), v = Linear(x, block.Value);
        int heads = Config.Heads, size = Config.HeadSize, n = x.Length;

        var concat = NewMatrix(n, Config.EmbeddingSize);
        for (int h = 0; h < heads; h++)
        {
            float[][] Q = Slice(q, h * size, size), K = Slice(k, h * size, size), V = Slice(v, h * size, size);
            for (int t = 0; t < n; t++)
                AttendAt(t, Q, K, V).CopyTo(concat[t], h * size); // head h fills columns h*64 .. h*64+63

            if (AttentionMaps != null) Record(layer, h, Q, K);
        }

        return Linear(concat, block.AttentionOut);
    }

    /// <summary>Keeps one head's full attention pattern, for the heatmap and the "it → animal" slide.</summary>
    private void Record(int layer, int head, float[][] Q, float[][] K)
    {
        AttentionMaps![layer] ??= new float[Config.Heads][][];
        AttentionMaps[layer][head] = Enumerable.Range(0, Q.Length).Select(t => AttentionWeights(t, Q, K)).ToArray();
    }

    /// <summary>Columns [start, start + size) of every row: one head's share of the 768 numbers.</summary>
    private static float[][] Slice(float[][] m, int start, int size) =>
        m.Select(row => row.AsSpan(start, size).ToArray()).ToArray();
}
