using NoMagic;

/// <summary>An LLM is one function, called in a loop.</summary>
sealed class Generator(Gpt2 model, Tokenizer tokenizer, SamplingSettings sampling, Random rng, bool useCache = true)
{
    private readonly CachedForward cached = new(model);

    public void Run(string prompt, int count)
    {
        var tokens = tokenizer.Encode(prompt);
        Console.Write(prompt);
        for (int i = 0; i < count; i++)
        {
            int next = NextToken(tokens);     // the whole model lives in here
            tokens.Add(next);
            Console.Write(tokenizer.Decode(next));
        }
    }

    /// <summary>Score every possible next token, then pick one.</summary>
    int NextToken(List<int> tokens)
    {
        float[] logits = useCache
            ? cached.Next(tokens)                                               // only the new token
            : model.Forward(tokens.TakeLast(model.Config.ContextLength).ToArray()); // everything, every time
        return sampling.Choose(logits, tokens, rng);
    }
}
