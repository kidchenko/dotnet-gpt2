namespace NoMagic.Tests;

/// <summary>A [Fact] that is skipped (not silently passed) when weights/ hasn't been downloaded.</summary>
public sealed class WeightsFactAttribute : FactAttribute
{
    public WeightsFactAttribute()
    {
        if (WeightsFolder.Find() is null) Skip = "Run tools/download-weights.sh first";
    }
}

/// <summary>Loads GPT-2 once and shares it across tests (loading takes about a second).</summary>
public sealed class ModelFixture
{
    private readonly Lazy<Gpt2> _model = new(() => Gpt2.Load(WeightsFolder.FindOrThrow()));
    private readonly Lazy<Tokenizer> _tokenizer = new(() => Tokenizer.Load(WeightsFolder.FindOrThrow()));
    public Gpt2 Model => _model.Value;
    public Tokenizer Tokenizer => _tokenizer.Value;
}
