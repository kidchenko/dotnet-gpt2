namespace NoMagic.Tests;

public class TokenizerTests(ModelFixture fixture) : IClassFixture<ModelFixture>
{
    [WeightsFact]
    public void TheCatSat_HasKnownIds() =>
        Assert.Equal([464, 3797, 3332], fixture.Tokenizer.Encode("The cat sat"));

    [WeightsFact]
    public void MatchesHuggingFaceIds() =>
        Assert.Equal([464, 3616, 286, 1204, 318], fixture.Tokenizer.Encode("The meaning of life is"));

    [WeightsTheory]
    [InlineData("Hello, how are you?")]
    [InlineData("สวัสดีครับ คุณสบายดีไหม")]
    [InlineData("It's 2026 — émojis 🐈 and\n\ttabs   too!")]
    public void EncodeThenDecode_GivesBackTheSameText(string text) =>
        Assert.Equal(text, fixture.Tokenizer.Decode(fixture.Tokenizer.Encode(text)));

    [WeightsFact]
    public void Thai_NeedsManyMoreTokensThanEnglish()
    {
        int english = fixture.Tokenizer.Encode("Hello, how are you?").Count;
        int thai = fixture.Tokenizer.Encode("สวัสดีครับ คุณสบายดีไหม").Count;
        Assert.Equal(6, english);
        Assert.True(thai > 5 * english, $"thai={thai}, english={english}");
    }
}

public sealed class WeightsTheoryAttribute : TheoryAttribute
{
    public WeightsTheoryAttribute()
    {
        if (WeightsFolder.Find() is null) Skip = "Run tools/download-weights.sh first";
    }
}
