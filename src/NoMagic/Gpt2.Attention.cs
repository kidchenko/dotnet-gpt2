namespace NoMagic;

public sealed partial class Gpt2
{
    /// <summary>
    /// What token t learns by looking at the tokens before it (one head).
    /// query = "what am I looking for?", K = "what does each token contain?", V = "what does it hand over?".
    /// </summary>
    float[] AttendAt(int t, float[] query, float[][] K, float[][] V, Action<float[]>? watch = null)
    {
        var scores = new float[t + 1];
        for (int j = 0; j <= t; j++)                                 // causal: only look backwards
            scores[j] = Dot(query, K[j]) / MathF.Sqrt(query.Length); // "how relevant is j to me?"
        float[] weights = Softmax(scores);                         // weights that sum to 1
        watch?.Invoke(weights);                                    // (lets the visualizer see them)
        var output = new float[V[0].Length];
        for (int j = 0; j <= t; j++)
            for (int i = 0; i < output.Length; i++)
                output[i] += weights[j] * V[j][i];                 // blend what the others share
        return output;
    }

    /// <summary>
    /// Multi-head attention: 12 heads of 64 numbers each look for different things,
    /// then their answers are glued back to 768 and mixed by an output projection.
    /// </summary>
    private float[][] Attention(float[][] x, BlockWeights block)
    {
        float[][] q = Linear(x, block.Query), k = Linear(x, block.Key), v = Linear(x, block.Value);
        var output = NewMatrix(x.Length, Config.EmbeddingSize);

        for (int h = 0; h < Config.Heads; h++)
        {
            float[][] Q = Head(q, h), K = Head(k, h), V = Head(v, h); // this head's 64 columns
            for (int t = 0; t < x.Length; t++)
                Attend(t, Q[t], K, V, block, h).CopyTo(output[t], h * Config.HeadSize); // side by side
        }
        return Linear(output, block.AttentionOut); // mix the 12 heads' answers together
    }

    /// <summary>Head h's share of each token's 768 numbers: columns h*64 to h*64+63.</summary>
    private float[][] Head(float[][] m, int h) =>
        m.Select(row => row.AsSpan(h * Config.HeadSize, Config.HeadSize).ToArray()).ToArray();
}
