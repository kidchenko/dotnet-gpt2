namespace NoMagic;

/// <summary>Finds the weights/ folder that tools/download-weights.sh fills.</summary>
public sealed record WeightsFolder(string Path)
{
    public string Model => System.IO.Path.Combine(Path, "model.safetensors");
    public string VocabJson => System.IO.Path.Combine(Path, "vocab.json");
    public string MergesTxt => System.IO.Path.Combine(Path, "merges.txt");

    public bool IsComplete => File.Exists(Model) && File.Exists(VocabJson) && File.Exists(MergesTxt);

    /// <summary>
    /// Looks for the weights/ folder: $NOMAGIC_WEIGHTS if it's set, otherwise up from the current and app folders.
    /// <paramref name="size"/> "small" lives in weights/ itself, "medium" in weights/gpt2-medium/.
    /// </summary>
    public static WeightsFolder? Find(string size = "small")
    {
        string sub = size == "small" ? "" : "gpt2-" + size;
        var fromEnv = Environment.GetEnvironmentVariable("NOMAGIC_WEIGHTS");
        if (!string.IsNullOrEmpty(fromEnv)) return new WeightsFolder(System.IO.Path.Combine(fromEnv, sub));

        foreach (var start in new[] { Directory.GetCurrentDirectory(), AppContext.BaseDirectory })
        {
            for (var dir = new DirectoryInfo(start); dir != null; dir = dir.Parent)
            {
                var candidate = new WeightsFolder(System.IO.Path.Combine(dir.FullName, "weights", sub));
                if (candidate.IsComplete) return candidate;
            }
        }
        return null;
    }

    public static WeightsFolder FindOrThrow(string size = "small") => Find(size) ?? throw new FileNotFoundException(
        $"GPT-2 {size} weights not found. Run tools/download-weights.sh {size} (or set NOMAGIC_WEIGHTS).");
}
