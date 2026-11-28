namespace NoMagic.Tests;

/// <summary>A [Fact] that is skipped (not silently passed) when weights/ hasn't been downloaded.</summary>
public sealed class WeightsFactAttribute : FactAttribute
{
    public WeightsFactAttribute(string size = "small")
    {
        if (WeightsFolder.Find(size) is not { IsComplete: true }) Skip = $"Run tools/download-weights.sh {size} first";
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

/// <summary>The same, for GPT-2 medium (only used when weights/gpt2-medium/ has been downloaded).</summary>
public sealed class MediumModelFixture
{
    private readonly Lazy<Gpt2> _model = new(() => Gpt2.Load(WeightsFolder.FindOrThrow("medium")));
    private readonly Lazy<Tokenizer> _tokenizer = new(() => Tokenizer.Load(WeightsFolder.FindOrThrow("medium")));
    public Gpt2 Model => _model.Value;
    public Tokenizer Tokenizer => _tokenizer.Value;
}
