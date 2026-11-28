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

            output.WriteLine($"\"{reference.Prompt}\"");
            output.WriteLine($"  {"token",-12} {"Python",12} {"C#",12} {"difference",12}");
            for (int i = 0; i < reference.FirstLogits.Length; i++)
            {
                string token = $"{i} '{fixture.Tokenizer.Decode(i)}'";
                float difference = logits[i] - reference.FirstLogits[i];
                output.WriteLine($"  {token,-12} {reference.FirstLogits[i],12:F6} {logits[i],12:F6} {difference,12:F6}");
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

public class SamplerTests
{
    [Fact]
    public void Sample_DoesNotChangeTheCallersLogits()
    {
        float[] logits = [1f, 2f, 3f];
        Sampler.Sample(logits, 0.5f, new Random(1));
        Assert.Equal([1f, 2f, 3f], logits);
    }

    [Fact]
    public void PickWeighted_FollowsTheProbabilities()
    {
        var rng = new Random(1);
        int[] counts = new int[3];
        for (int i = 0; i < 10_000; i++) counts[Sampler.PickWeighted([0.1f, 0.2f, 0.7f], rng)]++;
        Assert.InRange(counts[2] / 10_000f, 0.67f, 0.73f);
    }

    [Fact]
    public void Choose_AtTemperatureZero_IsArgMax() =>
        Assert.Equal(1, Sampler.Choose([0.5f, 9f, 9f, 1f], 0, new Random(1)));
}
