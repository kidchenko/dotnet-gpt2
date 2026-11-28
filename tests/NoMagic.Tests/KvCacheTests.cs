namespace NoMagic.Tests;

/// <summary>The KV cache is only a shortcut: it must give the same numbers as the plain forward pass.</summary>
public class KvCacheTests(ModelFixture fixture) : IClassFixture<ModelFixture>
{
    private int[] Tokens(string text) => fixture.Tokenizer.Encode(text).ToArray();

    [WeightsFact]
    public void OneTokenAtATime_GivesTheSameLogitsAsTheWholeText()
    {
        int[] tokens = Tokens("The animal didn't cross the street because it was too tired.");
        var cache = new KvCache(fixture.Model.Config);
        for (int t = 0; t < tokens.Length; t++)
        {
            float[] cached = fixture.Model.Forward([tokens[t]], cache);
            float[] plain = fixture.Model.Forward(tokens[..(t + 1)]);
            Assert.Equal(t + 1, cache.Length);
            AssertClose(plain, cached);
        }
    }

    [WeightsFact]
    public void PromptFirst_ThenOneToken_GivesTheSameLogits()
    {
        int[] tokens = Tokens("The meaning of life is to");
        var cache = new KvCache(fixture.Model.Config);
        fixture.Model.Forward(tokens[..^1], cache);                 // the prompt in one go
        AssertClose(fixture.Model.Forward(tokens), fixture.Model.Forward([tokens[^1]], cache));
    }

    [WeightsFact]
    public void CachedForward_StartsOverWhenTheTextShrinks()
    {
        var tokens = Tokens("The cat sat on the mat").ToList();
        var cached = new CachedForward(fixture.Model);
        cached.Next(tokens);
        tokens.RemoveAt(tokens.Count - 1);                          // like Undo on the Next word page
        AssertClose(fixture.Model.Forward([.. tokens]), cached.Next(tokens));
        tokens.Add(Tokens(" rug")[0]);
        AssertClose(fixture.Model.Forward([.. tokens]), cached.Next(tokens));
    }

    [WeightsFact]
    public void CachedGeneration_WritesTheSameTextAsUncached()
    {
        var sampling = new SamplingSettings(Temperature: 0.8f);
        List<int> Generate(bool useCache)
        {
            var rng = new Random(42);
            var tokens = Tokens("The meaning of life is").ToList();
            var cached = new CachedForward(fixture.Model);
            for (int i = 0; i < 15; i++)
            {
                float[] logits = useCache ? cached.Next(tokens) : fixture.Model.Forward([.. tokens]);
                tokens.Add(sampling.Choose(logits, tokens, rng));
            }
            return tokens;
        }
        Assert.Equal(Generate(useCache: false), Generate(useCache: true));
    }

    private static void AssertClose(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 0.001f);
    }
}
