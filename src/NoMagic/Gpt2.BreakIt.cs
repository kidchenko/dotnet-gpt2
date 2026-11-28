namespace NoMagic;

/// <summary>
/// Demo extras, kept out of the methods the slides show:
/// the "break it" switches and a hook for watching attention.
/// </summary>
public sealed partial class Gpt2
{
    /// <summary>The switches this model was loaded with.</summary>
    public BreakIt Breaks { get; private set; }

    /// <summary>
    /// Called for every (layer, head, token) with that token's attention weights over the tokens before it.
    /// Used by the visualizer and the `attention` command. Null = nobody is watching.
    /// </summary>
    public Action<int, int, int, float[]>? OnAttention { get; set; }

    /// <summary>
    /// Four of the five switches don't touch the code at all: they edit the numbers.
    /// A zero weight matrix outputs exactly zero, and adding zero to the residual stream changes nothing,
    /// so zeroing a part of the model is the same as deleting it.
    /// </summary>
    private void ApplyBreaks(BreakIt breaks)
    {
        Breaks = breaks;
        if (breaks.HasFlag(BreakIt.RandomWeights)) Randomize(seed: 42);
        if (breaks.HasFlag(BreakIt.NoPositions)) Zero(positionEmbeddings); // every position looks the same

        foreach (var block in blocks)
        {
            if (breaks.HasFlag(BreakIt.NoMlp)) Zero(block.MlpDown);   // every MLP outputs 0
            if (breaks.HasFlag(BreakIt.FirstBlockOnly) && block.Layer > 0)
            {
                Zero(block.AttentionOut);                              // blocks 2 to 12 add 0,
                Zero(block.MlpDown);                                   // only block 1 is left
            }
        }
    }

    /// <summary>
    /// How multi-head attention calls AttendAt. Normally that's all it does.
    /// "self-only" is the one switch that changes behaviour: token t sees only itself,
    /// so all it can get back is its own value vector.
    /// </summary>
    private float[] Attend(int t, float[] query, float[][] K, float[][] V, BlockWeights block, int head)
    {
        if (Breaks.HasFlag(BreakIt.SelfOnly))
        {
            OnAttention?.Invoke(block.Layer, head, t, OneHot(t + 1, t));
            return (float[])V[t].Clone();
        }

        var watcher = OnAttention;
        if (watcher is null) return AttendAt(t, query, K, V);
        return AttendAt(t, query, K, V, weights => watcher(block.Layer, head, t, weights)); // computed once
    }

    private static float[] OneHot(int length, int index)
    {
        var vector = new float[length];
        vector[index] = 1;
        return vector;
    }

    private static void Zero(LinearWeights layer)
    {
        Zero(layer.W);
        Array.Clear(layer.Bias);
    }

    private static void Zero(float[][] m)
    {
        foreach (var row in m) Array.Clear(row);
    }

    /// <summary>Break it: replace every learned number with noise of a similar size. Same code, no knowledge.</summary>
    private void Randomize(int seed)
    {
        var rng = new Random(seed);
        void Fill(float[] a) { for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() * 2 - 1) * 0.04f; }
        void FillAll(float[][] m) { foreach (var row in m) Fill(row); }

        FillAll(tokenEmbeddings);
        FillAll(positionEmbeddings);
        foreach (var block in blocks)
            foreach (var layer in new[] { block.Query, block.Key, block.Value, block.AttentionOut, block.MlpUp, block.MlpDown })
            {
                FillAll(layer.W);
                Fill(layer.Bias);
            }
        // LayerNorm Scale/Shift stay at their trained values so the numbers don't blow up;
        // the model still knows nothing about language.
    }
}
