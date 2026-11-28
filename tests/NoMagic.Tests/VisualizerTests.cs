using NoMagic.Visualizer;
using Xunit.Abstractions;

namespace NoMagic.Tests;

/// <summary>The visualizer's service, without a browser: the same numbers the panels draw.</summary>
public class VisualizerTests(ModelFixture fixture, ITestOutputHelper output) : IClassFixture<ModelFixture>
{
    private ModelService Service => ModelService.From(fixture.Model, fixture.Tokenizer);

    [WeightsFact]
    public async Task Attention_ItLooksAtAnimal_InLayer4Head3()
    {
        var maps = await Service.AttentionAsync("The animal didn't cross the street because it was too tired.");
        int it = maps.Find("it"), animal = maps.Find("animal");

        float weight = maps.Row(layer: 4, head: 3, query: it)[animal];
        var best = maps.RankHeads(it, animal);
        output.WriteLine($"layer 4 head 3: it → animal = {weight:P1}");
        foreach (var head in best.Take(3)) output.WriteLine($"  layer {head.Layer} head {head.Head}  {head.Weight:P1}");

        Assert.Equal(0.846f, weight, 0.005f);
        Assert.Equal((4, 3), (best[0].Layer, best[0].Head));
        Assert.Null(fixture.Model.OnAttention); // the listener is removed afterwards
    }

    [WeightsFact]
    public async Task TopK_MatchesTheSampler()
    {
        var guesses = await Service.TopKAsync("The cat sat on the", 3);
        foreach (var guess in guesses) output.WriteLine($"'{guess.Text}' {guess.Probability:P1}");

        var expected = Sampler.TopK(fixture.Model.Forward(fixture.Tokenizer.Encode("The cat sat on the").ToArray()), 3);
        Assert.Equal(expected.Select(x => fixture.Tokenizer.Decode(x.Token)), guesses.Select(g => g.Text));
    }

    [WeightsFact]
    public async Task Generate_StreamsOneTokenAtATime_AndTheSeedRepeats()
    {
        async Task<List<string>> Run()
        {
            var pieces = new List<string>();
            await foreach (var piece in Service.GenerateAsync("The cat sat", new SamplingSettings(0.8f), seed: 1, count: 5)) pieces.Add(piece);
            return pieces;
        }
        var first = await Run();
        output.WriteLine("The cat sat" + string.Concat(first));

        Assert.Equal(5, first.Count);
        Assert.Equal(first, await Run());
    }

    [WeightsFact]
    public async Task Embeddings_AreWhatPlusWhere_AndSimilarWordsAreNeighbours()
    {
        var tokens = await Service.EmbedAsync("The cat sat");
        Assert.Equal([464, 3797, 3332], tokens.Select(t => t.Id));
        var cat = tokens[1];
        Assert.Equal(768, cat.Sum.Length);
        Assert.Equal(cat.What[5] + cat.Where[5], cat.Sum[5]); // what + where, the first line of Forward

        int Id(string word) => fixture.Tokenizer.Encode(word)[0];
        var nearCat = await Service.NearestAsync(Id(" cat"), 10);
        var nearBangkok = await Service.NearestAsync(Id(" Bangkok"), 3);
        output.WriteLine(string.Join(", ", nearCat.Select(n => $"'{n.Text}' {n.Similarity:F2}")));
        output.WriteLine(string.Join(", ", nearBangkok.Select(n => $"'{n.Text}' {n.Similarity:F2}")));

        Assert.Contains(nearCat, n => n.Text == " dog");
        Assert.Contains(nearCat, n => n.Text == " kitten");
        Assert.Equal(" Thailand", nearBangkok[0].Text);

        var compare = await Service.CompareAsync(Id(" cat"), ["dog", "democracy"]);
        Assert.True(compare[0].Similarity > compare[1].Similarity); // a cat is more like a dog than like democracy
    }
}
