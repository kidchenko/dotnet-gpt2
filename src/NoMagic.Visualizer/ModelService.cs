using System.Runtime.CompilerServices;
using NoMagic;

namespace NoMagic.Visualizer;

/// <summary>
/// The one GPT-2 the whole app shares. It's the same model the CLI runs, in the same process.
/// Gpt2 is not thread-safe (OnAttention is a plain property), and every browser tab is its own
/// Blazor circuit, so each call takes a one-at-a-time lock and runs off the UI thread.
/// </summary>
public sealed class ModelService
{
    private readonly Task<(Gpt2 Model, Tokenizer Tokenizer)> _loading;
    private readonly SemaphoreSlim _oneAtATime = new(1, 1);

    /// <summary>Starts loading the weights in the background (about 1–2 seconds).</summary>
    public ModelService() : this(Task.Run(() =>
    {
        var weights = WeightsFolder.FindOrThrow();
        return (Gpt2.Load(weights), Tokenizer.Load(weights));
    }))
    { }

    private ModelService(Task<(Gpt2, Tokenizer)> loading) => _loading = loading;

    /// <summary>For tests: wrap a model that is already loaded.</summary>
    public static ModelService From(Gpt2 model, Tokenizer tokenizer) => new(Task.FromResult((model, tokenizer)));

    /// <summary>Completes when the weights are in memory (or faults if they aren't on disk).</summary>
    public Task Ready => _loading;

    public bool IsLoaded => _loading.IsCompletedSuccessfully;

    /// <summary>Why loading failed, in one line, or null if it didn't (yet).</summary>
    public string? LoadError => _loading.IsFaulted ? _loading.Exception!.GetBaseException().Message : null;

    /// <summary>Runs one model call: waits for our turn, then does the work on a background thread.</summary>
    private async Task<T> Run<T>(Func<Gpt2, Tokenizer, T> work, CancellationToken cancel = default)
    {
        var (model, tokenizer) = await _loading;
        await _oneAtATime.WaitAsync(cancel);
        try { return await Task.Run(() => work(model, tokenizer), cancel); }
        finally { _oneAtATime.Release(); }
    }

    /// <summary>The model's top-k guesses for the next token (the "guess the next word" slide).</summary>
    public Task<Guess[]> TopKAsync(string text, int k) => Run((model, tokenizer) =>
    {
        float[] logits = model.Forward(tokenizer.Encode(text).ToArray());
        return Sampler.TopK(logits, k).Select(x => new Guess(tokenizer.Decode(x.Token), x.Probability)).ToArray();
    });

    /// <summary>
    /// One forward pass with a listener on attention: every head, in every layer, for every token.
    /// Same recording as the CLI's `attention` command.
    /// </summary>
    public Task<AttentionMaps> AttentionAsync(string text) => Run((model, tokenizer) =>
    {
        var ids = tokenizer.Encode(text);

        // weights[layer][head][query] = how much that query token looked at each token before it
        var weights = new float[model.Config.Layers][][][];
        for (int l = 0; l < weights.Length; l++)
        {
            weights[l] = new float[model.Config.Heads][][];
            for (int h = 0; h < weights[l].Length; h++) weights[l][h] = new float[ids.Count][];
        }
        model.OnAttention = (layer, head, t, row) => weights[layer][head][t] = row;
        try { model.Forward(ids.ToArray()); }
        finally { model.OnAttention = null; } // stop listening, even if something went wrong

        return new AttentionMaps(ids.Select(id => tokenizer.Decode(id)).ToArray(), weights);
    });

    /// <summary>
    /// Live generation, one token at a time: predict, pick, append, hand the new text to the page.
    /// The same loop as the CLI's Generator, but it streams to a web page instead of the console.
    /// Each token takes the lock on its own, so two tabs generating at once take turns.
    /// </summary>
    public async IAsyncEnumerable<string> GenerateAsync(
        string prompt, float temperature, int seed, int count, [EnumeratorCancellation] CancellationToken cancel = default)
    {
        var (model, tokenizer) = await _loading;
        var tokens = tokenizer.Encode(prompt);
        var rng = new Random(seed); // same seed + same temperature = same story
        for (int i = 0; i < count; i++)
        {
            int next = await Run((m, _) =>
            {
                var context = tokens.TakeLast(m.Config.ContextLength).ToArray(); // at most 1,024 tokens
                return Sampler.Choose(m.Forward(context), temperature, rng);
            }, cancel);
            tokens.Add(next);
            yield return tokenizer.Decode(next);
        }
    }
}

/// <summary>One possible next token and how likely the model thinks it is.</summary>
public sealed record Guess(string Text, float Probability);

/// <summary>A head, and how much one token looked at another in it.</summary>
public sealed record HeadScore(int Layer, int Head, float Weight);

/// <summary>Everything attention did for one sentence: Weights[layer][head][query][key].</summary>
public sealed record AttentionMaps(string[] Tokens, float[][][][] Weights)
{
    /// <summary>Where token "query" looked, in one head: one weight per token up to and including itself.</summary>
    public float[] Row(int layer, int head, int query) => Weights[layer][head][query];

    /// <summary>The first token that is this word (ignoring case and the leading space), or -1.</summary>
    public int Find(string word) =>
        Array.FindIndex(Tokens, t => t.Trim().Equals(word.Trim(), StringComparison.OrdinalIgnoreCase));

    /// <summary>All 144 heads, ranked by how much token "query" attends to token "key" (the CLI's --from/--to).</summary>
    public HeadScore[] RankHeads(int query, int key) =>
        (from l in Enumerable.Range(0, Weights.Length)
         from h in Enumerable.Range(0, Weights[l].Length)
         select new HeadScore(l, h, Weights[l][h][query][key]))
        .OrderByDescending(x => x.Weight)
        .ToArray();
}
