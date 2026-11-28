using System.Text.Json;
using Xunit.Abstractions;

namespace NoMagic.Tests;

/// <summary>The correctness slide: our C# logits vs Hugging Face's, number by number.</summary>
public class LogitsTests(ModelFixture fixture, ITestOutputHelper output) : IClassFixture<ModelFixture>
{
    internal sealed record Reference(string Prompt, int[] Tokens, float[] FirstLogits, int Argmax);

    [WeightsFact]
    public void Logits_MatchPythonReference() =>
        CompareWithPython(fixture.Model, fixture.Tokenizer, "reference-logits.json", output);

    /// <summary>Runs every reference prompt through our model and checks the logits, number by number.</summary>
    internal static void CompareWithPython(Gpt2 model, Tokenizer tokenizer, string file, ITestOutputHelper output)
    {
        var references = JsonSerializer.Deserialize<Reference[]>(
            File.ReadAllText(Path.Combine(AppContext.BaseDirectory, file)),
            new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower })!;

        foreach (var reference in references)
        {
            Assert.Equal(reference.Tokens, tokenizer.Encode(reference.Prompt));
            float[] logits = model.Forward(reference.Tokens);

            output.WriteLine($"\"{reference.Prompt}\"");
            output.WriteLine($"  {"token",-12} {"Python",12} {"C#",12} {"difference",12}");
            for (int i = 0; i < reference.FirstLogits.Length; i++)
            {
                string token = $"{i} '{tokenizer.Decode(i)}'";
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

    [Fact]
    public void TopP_KeepsTheLikelyTokens_AndDropsTheTail()
    {
        float[] kept = Sampler.TopP([0.05f, 0.5f, 0.15f, 0.3f], 0.8f); // 0.5 + 0.3 = 0.8: enough
        Assert.Equal([0f, 0.625f, 0f, 0.375f], kept);                  // the two survivors, scaled to add up to 1
        float[] all = [0.2f, 0.8f];
        Assert.Same(all, Sampler.TopP(all, 1f));                       // 1 = off
    }

    [Fact]
    public void PenalizeRepeats_PushesUsedTokensDown_WhicheverSignTheyHave()
    {
        float[] logits = [2f, -2f, 3f];
        float[] penalized = Sampler.PenalizeRepeats(logits, [0, 1, 1], 2f);
        Assert.Equal([1f, -4f, 3f], penalized); // 2 / 2, -2 * 2, and token 2 was never used
        Assert.Equal([2f, -2f, 3f], logits);    // the caller's logits are untouched
    }

    [Fact]
    public void SamplingSettings_Defaults_PickExactlyLikePlainTemperature()
    {
        var rng1 = new Random(7); var rng2 = new Random(7);
        float[] logits = Enumerable.Range(0, 100).Select(i => MathF.Sin(i)).ToArray();
        for (int i = 0; i < 50; i++)
            Assert.Equal(Sampler.Choose(logits, 0.8f, rng1), new SamplingSettings(0.8f).Choose(logits, [1, 2, 3], rng2));
    }
}

/// <summary>GPT-2 medium (355M): the same code, bigger numbers, checked the same way.</summary>
public class MediumLogitsTests(MediumModelFixture fixture, ITestOutputHelper output) : IClassFixture<MediumModelFixture>
{
    [WeightsFact("medium")]
    public void Logits_MatchPythonReference()
    {
        Assert.Equal((1024, 24, 16), (fixture.Model.Config.EmbeddingSize, fixture.Model.Config.Layers, fixture.Model.Config.Heads));
        LogitsTests.CompareWithPython(fixture.Model, fixture.Tokenizer, "reference-logits-medium.json", output);
    }
}
