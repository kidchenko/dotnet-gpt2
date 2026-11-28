namespace NoMagic;

/// <summary>
/// The KV cache: every token's keys and values, remembered per layer and per head.
/// Without it, writing token 100 re-runs the whole model over tokens 1 to 99 just to get their keys and values back.
/// Those never change (a token can't look forward, so later tokens don't affect it), so we keep them instead.
/// </summary>
public sealed class KvCache
{
    // Keys[layer][head] = one 64-number key per token so far. Values works the same way.
    internal List<float[]>[][] Keys { get; }
    internal List<float[]>[][] Values { get; }

    /// <summary>How many tokens the cache holds: the position the next token will get.</summary>
    public int Length { get; internal set; }

    public KvCache(Gpt2Config config)
    {
        Keys = NewLists(config);
        Values = NewLists(config);
    }

    private static List<float[]>[][] NewLists(Gpt2Config config) =>
        Enumerable.Range(0, config.Layers)
            .Select(_ => Enumerable.Range(0, config.Heads).Select(_ => new List<float[]>()).ToArray())
            .ToArray();
}

public sealed partial class Gpt2
{
    /// <summary>
    /// The same forward pass, for new tokens only: the cache supplies the keys and values of the tokens before them.
    /// Pass the whole prompt the first time, then one token per call. The logits are the same as Forward(all tokens).
    /// </summary>
    public float[] Forward(int[] newTokens, KvCache cache)
    {
        int start = cache.Length;                                     // where the new tokens sit
        var x = Embed(newTokens, firstPosition: start);
        foreach (var block in blocks)
        {
            x = Add(x, Attention(LayerNorm(x, block.AttentionNorm), block, cache, start));
            x = Add(x, Mlp(LayerNorm(x, block.MlpNorm), block));
        }
        cache.Length = start + newTokens.Length;
        x = LayerNorm(x, finalNorm);
        return Logits(x[^1]);
    }

    /// <summary>
    /// Multi-head attention with a cache: work out Q, K and V for the new tokens only,
    /// add the new keys and values to the cache, then let each new token attend over everything cached.
    /// </summary>
    private float[][] Attention(float[][] x, BlockWeights block, KvCache cache, int start)
    {
        float[][] q = Linear(x, block.Query), k = Linear(x, block.Key), v = Linear(x, block.Value);
        var output = NewMatrix(x.Length, Config.EmbeddingSize);

        for (int h = 0; h < Config.Heads; h++)
        {
            List<float[]> keys = cache.Keys[block.Layer][h], values = cache.Values[block.Layer][h];
            keys.AddRange(Head(k, h));                                // remembered for every later token
            values.AddRange(Head(v, h));
            float[][] Q = Head(q, h), K = [.. keys], V = [.. values];
            for (int i = 0; i < x.Length; i++)
                Attend(start + i, Q[i], K, V, block, h).CopyTo(output[i], h * Config.HeadSize);
        }
        return Linear(output, block.AttentionOut);
    }
}

/// <summary>
/// Keeps a KV cache in step with a growing list of tokens: each call only runs the tokens it hasn't seen.
/// GPT-2 has 1,024 positions. When they run out, it starts a fresh cache from the last 512 tokens
/// (one slow step, then fast again), where the uncached loop would re-read the last 1,024 every time.
/// </summary>
public sealed class CachedForward(Gpt2 model)
{
    private KvCache cache = new(model.Config);
    private int first; // tokens[first] is the token at position 0 of the cache

    /// <summary>
    /// The logits after the last token, the same as model.Forward(tokens).
    /// The list should only grow between calls. If it didn't, the cache starts over.
    /// </summary>
    public float[] Next(IReadOnlyList<int> tokens)
    {
        int room = model.Config.ContextLength;
        int seen = first + cache.Length;                       // tokens the cache already holds
        bool nothingNew = seen >= tokens.Count;
        bool outOfRoom = tokens.Count - first > room;
        if (nothingNew || outOfRoom)
        {
            first = tokens.Count > room ? tokens.Count - room / 2 : 0; // keep the last 512, or all of them
            cache = new KvCache(model.Config);
            seen = first;
        }
        return model.Forward(tokens.Skip(seen).ToArray(), cache);
    }
}
