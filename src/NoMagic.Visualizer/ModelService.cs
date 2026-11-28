using System.Runtime.CompilerServices;
using System.Numerics.Tensors;
using NoMagic;

namespace NoMagic.Visualizer;

/// <summary>
/// The one GPT-2 the whole app shares. It's the same model the CLI runs, in the same process.
/// Gpt2 is not thread-safe (OnAttention is a plain property), and every browser tab is its own
/// Blazor circuit, so each call takes a one-at-a-time lock and runs off the UI thread.
/// Small is loaded at startup (or medium with `--model medium`). The header can switch between them;
/// each size is loaded the first time it's picked and then kept in memory.
/// </summary>
public sealed class ModelService
{
    public static readonly string[] Sizes = ["small", "medium"];

    private readonly Dictionary<string, Task<(Gpt2 Model, Tokenizer Tokenizer)>> _models = [];
    private readonly SemaphoreSlim _oneAtATime = new(1, 1);

    public ModelService(IConfiguration configuration) => Use(configuration["model"] ?? "small");

    private ModelService(Gpt2 model, Tokenizer tokenizer)
    {
        Size = "small";
        _models[Size] = Task.FromResult((model, tokenizer));
    }

    /// <summary>For tests: wrap a model that is already loaded.</summary>
    public static ModelService From(Gpt2 model, Tokenizer tokenizer) => new(model, tokenizer);

    /// <summary>The model every page uses now: "small" (124M) or "medium" (355M).</summary>
    public string Size { get; private set; } = "small";

    /// <summary>Is this size downloaded? (tools/download-weights.sh medium)</summary>
    public static bool IsDownloaded(string size) => WeightsFolder.Find(size) is { IsComplete: true };

    /// <summary>Switches every page to another size, loading it in the background the first time (about 1 to 3 seconds).</summary>
    public void Use(string size)
    {
        if (!Sizes.Contains(size)) throw new ArgumentException($"Unknown model '{size}'. Use: {string.Join(", ", Sizes)}");
        Size = size;
        if (!_models.ContainsKey(size))
            _models[size] = Task.Run(() =>
            {
                var weights = WeightsFolder.FindOrThrow(size);
                return (Gpt2.Load(weights), Tokenizer.Load(weights));
            });
    }

    private Task<(Gpt2 Model, Tokenizer Tokenizer)> Loading => _models[Size];

    /// <summary>Completes when the weights are in memory (or faults if they aren't on disk).</summary>
    public Task Ready => Loading;

    public bool IsLoaded => Loading.IsCompletedSuccessfully;

    /// <summary>The loaded model's shape (768 numbers per token for small, 1,024 for medium).</summary>
    public Gpt2Config Config => IsLoaded ? Loading.Result.Model.Config : Gpt2Config.Small;

    /// <summary>Why loading failed, in one line, or null if it didn't (yet).</summary>
    public string? LoadError => Loading.IsFaulted ? Loading.Exception!.GetBaseException().Message : null;

    /// <summary>Runs one model call: waits for our turn, then does the work on a background thread.</summary>
    private async Task<T> Run<T>(Func<Gpt2, Tokenizer, T> work, CancellationToken cancel = default)
    {
        var (model, tokenizer) = await Loading;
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
    /// The same loop as the CLI's Generator, with the same KV cache, but it streams to a web page.
    /// Each token takes the lock on its own, so two tabs generating at once take turns.
    /// </summary>
    public async IAsyncEnumerable<string> GenerateAsync(
        string prompt, SamplingSettings sampling, int seed, int count, [EnumeratorCancellation] CancellationToken cancel = default)
    {
        var (model, tokenizer) = await Loading;
        var tokens = tokenizer.Encode(prompt);
        var cached = new CachedForward(model); // only the new token runs through the model each step
        var rng = new Random(seed);            // same seed + same settings = same story
        for (int i = 0; i < count; i++)
        {
            int next = await Run((_, _) => sampling.Choose(cached.Next(tokens), tokens, rng), cancel);
            tokens.Add(next);
            yield return tokenizer.Decode(next);
        }
    }

    /// <summary>
    /// The first step of the forward pass, made visible: for every token, what it is (token embedding),
    /// where it is (position embedding), and their sum, which is what block 0 actually receives.
    /// </summary>
    public Task<EmbeddedToken[]> EmbedAsync(string text) => Run((model, tokenizer) =>
        tokenizer.Encode(text).Take(model.Config.ContextLength).Select((id, position) =>
        {
            float[] what = model.TokenEmbedding(id).ToArray();
            float[] where = model.PositionEmbedding(position).ToArray();
            float[] sum = new float[what.Length];
            for (int i = 0; i < sum.Length; i++) sum[i] = what[i] + where[i];
            return new EmbeddedToken(id, tokenizer.Decode(id), position, what, where, sum);
        }).ToArray());

    /// <summary>
    /// The tokens whose embeddings point the most the same way as this one's (cosine similarity).
    /// Nobody told GPT-2 what words mean: tokens used in similar places just ended up with similar numbers.
    /// </summary>
    public Task<Neighbour[]> NearestAsync(int token, int k) => Run((model, tokenizer) =>
    {
        float[] lengths = EmbeddingLengths(model);
        var me = model.TokenEmbedding(token);
        var best = new Neighbour[model.Config.VocabSize];
        for (int other = 0; other < best.Length; other++)
        {
            float similarity = TensorPrimitives.Dot(me, model.TokenEmbedding(other)) / (lengths[token] * lengths[other]);
            best[other] = new Neighbour(other, tokenizer.Decode(other), similarity);
        }
        return best.Where(n => n.Token != token).OrderByDescending(n => n.Similarity).Take(k).ToArray();
    });

    /// <summary>How similar this token is to each word typed (the word's first token, with a leading space).</summary>
    public Task<Neighbour[]> CompareAsync(int token, IEnumerable<string> words) => Run((model, tokenizer) =>
    {
        float[] lengths = EmbeddingLengths(model);
        return words.Select(word =>
        {
            var ids = tokenizer.Encode(" " + word.Trim());
            int other = ids[0];
            float similarity = TensorPrimitives.Dot(model.TokenEmbedding(token), model.TokenEmbedding(other))
                               / (lengths[token] * lengths[other]);
            return new Neighbour(other, tokenizer.Decode(other), similarity, Pieces: ids.Count);
        }).ToArray();
    });

    private readonly Dictionary<Gpt2, float[]> _lengths = []; // every token's embedding length, once per model

    private float[] EmbeddingLengths(Gpt2 model) => _lengths.TryGetValue(model, out var lengths) ? lengths
        : _lengths[model] = Enumerable.Range(0, model.Config.VocabSize)
            .Select(t => MathF.Sqrt(TensorPrimitives.Dot(model.TokenEmbedding(t), model.TokenEmbedding(t)))).ToArray();
}

/// <summary>One token's three embedding vectors: what it is, where it is, and the sum the blocks receive.</summary>
public sealed record EmbeddedToken(int Id, string Text, int Position, float[] What, float[] Where, float[] Sum);

/// <summary>A token and how similar its embedding is to another one (1 = same direction, 0 = unrelated).</summary>
public sealed record Neighbour(int Token, string Text, float Similarity, int Pieces = 1);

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
