namespace NoMagic;

/// <summary>
/// Switches that deliberately damage the model, for the "break it" slide.
/// Each one removes a single idea so we can hear what that idea was doing.
/// </summary>
[Flags]
public enum BreakIt
{
    None = 0,
    NoPositions = 1 << 0,    // forget word order: zero the position embeddings
    SelfOnly = 1 << 1,       // each token attends only to itself: no context
    FirstBlockOnly = 1 << 2, // run 1 block instead of 12
    NoMlp = 1 << 3,          // skip every MLP: attention only
    RandomWeights = 1 << 4,  // same code, untrained numbers
}

public static class BreakItNames
{
    public static readonly IReadOnlyDictionary<string, BreakIt> ByName = new Dictionary<string, BreakIt>
    {
        ["no-positions"] = BreakIt.NoPositions,
        ["self-only"] = BreakIt.SelfOnly,
        ["first-block"] = BreakIt.FirstBlockOnly,
        ["no-mlp"] = BreakIt.NoMlp,
        ["random-weights"] = BreakIt.RandomWeights,
    };
}
