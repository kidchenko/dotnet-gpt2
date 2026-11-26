using NoMagic;

/// <summary>An LLM is one function, called in a loop.</summary>
sealed class Generator(Gpt2 model, Tokenizer tokenizer, float temperature, Random rng)
{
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
        var context = tokens.TakeLast(model.Config.ContextLength).ToArray(); // at most 1,024 tokens
        float[] logits = model.Forward(context);
        return Sampler.Choose(logits, temperature, rng);
    }
}
