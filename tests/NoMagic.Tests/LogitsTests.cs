using System.Text.Json;
using Xunit.Abstractions;

namespace NoMagic.Tests;

/// <summary>The correctness slide: our C# logits vs Hugging Face's, number by number.</summary>
public class LogitsTests(ModelFixture fixture, ITestOutputHelper output) : IClassFixture<ModelFixture>
{
    private sealed record Reference(string Prompt, int[] Tokens, float[] FirstLogits, int Argmax);

    private static Reference[] LoadReference() => JsonSerializer.Deserialize<Reference[]>(
        File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "reference-logits.json")),
        new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower })!;

    [WeightsFact]
    public void Logits_MatchPythonReference()
    {
        foreach (var reference in LoadReference())
        {
            Assert.Equal(reference.Tokens, fixture.Tokenizer.Encode(reference.Prompt));
            float[] logits = fixture.Model.Forward(reference.Tokens);

            output.WriteLine($"\"{reference.Prompt}\"\n   Python        C#");
            for (int i = 0; i < reference.FirstLogits.Length; i++)
            {
                output.WriteLine($"  {reference.FirstLogits[i],10:F4}  {logits[i],10:F4}");
                Assert.Equal(reference.FirstLogits[i], logits[i], 0.001f); // ~4 decimals on numbers around -100
            }
            Assert.Equal(reference.Argmax, Array.IndexOf(logits, logits.Max()));
        }
    }

    [Fact]
    public void SimdDot_EqualsTheLoop()
    {
        var rng = new Random(1);
        float[] a = Enumerable.Range(0, 768).Select(_ => rng.NextSingle()).ToArray();
        float[] b = Enumerable.Range(0, 768).Select(_ => rng.NextSingle()).ToArray();
        Assert.Equal(Gpt2.DotLoop(a, b), Gpt2.Dot(a, b), 0.001f);
    }

    [Fact]
    public void Softmax_AddsUpToOne() =>
        Assert.Equal(1f, Gpt2.Softmax([1f, 2f, 3f, -50f]).Sum(), 0.0001f);
}
