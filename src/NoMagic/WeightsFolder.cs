namespace NoMagic;

/// <summary>Finds the weights/ folder that tools/download-weights.sh fills.</summary>
public sealed record WeightsFolder(string Path)
{
    public string Model => System.IO.Path.Combine(Path, "model.safetensors");
    public string VocabJson => System.IO.Path.Combine(Path, "vocab.json");
    public string MergesTxt => System.IO.Path.Combine(Path, "merges.txt");

    public bool IsComplete => File.Exists(Model) && File.Exists(VocabJson) && File.Exists(MergesTxt);

    /// <summary>Uses $NOMAGIC_WEIGHTS, or walks up from the current and app folders looking for weights/.</summary>
    public static WeightsFolder? Find()
    {
        var fromEnv = Environment.GetEnvironmentVariable("NOMAGIC_WEIGHTS");
        if (!string.IsNullOrEmpty(fromEnv)) return new WeightsFolder(fromEnv);

        foreach (var start in new[] { Directory.GetCurrentDirectory(), AppContext.BaseDirectory })
        {
            for (var dir = new DirectoryInfo(start); dir != null; dir = dir.Parent)
            {
                var candidate = new WeightsFolder(System.IO.Path.Combine(dir.FullName, "weights"));
                if (candidate.IsComplete) return candidate;
            }
        }
        return null;
    }

    public static WeightsFolder FindOrThrow() => Find() ?? throw new FileNotFoundException(
        "GPT-2 weights not found. Run tools/download-weights.sh (or set NOMAGIC_WEIGHTS).");
}
