using NoMagic;

/// <summary>
/// Usage:
///   nomagic "The meaning of life is" [--temperature 0.8] [--tokens 40] [--seed 1] [--break no-positions]
///           [--top-p 0.9] [--penalty 1.3] [--no-cache]
///   nomagic tokens "Hello, how are you?"
///   nomagic topk "The cat sat on the" [--k 3]
///   nomagic attention "The animal didn't cross the street because it was too tired." --from it --to animal
///   nomagic attention "..." --from it --layer 5 --head 1
///   nomagic info
///   add --model medium to any command to use GPT-2 medium (355M) instead of small (124M)
/// </summary>
sealed class Options
{
    private static readonly string[] Commands = ["generate", "tokens", "topk", "attention", "info"];

    public string Command { get; private set; } = "generate";
    public string Text { get; private set; } = "The cat sat";
    public float Temperature { get; private set; } = 0.8f;
    public int Tokens { get; private set; } = 40;
    public float TopP { get; private set; } = 1f;              // 1 = off
    public float Penalty { get; private set; } = 1f;           // 1 = off
    public bool UseCache { get; private set; } = true;
    public string Model { get; private set; } = "small";
    public int? Seed { get; private set; }
    public int K { get; private set; } = 5;
    public BreakIt Break { get; private set; } = BreakIt.None;
    public string? From { get; private set; }
    public string? To { get; private set; }
    public int? Layer { get; private set; }
    public int? Head { get; private set; }

    public static Options Parse(string[] args)
    {
        var options = new Options();
        var rest = new List<string>();
        for (int i = 0; i < args.Length; i++)
        {
            string Value() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"{args[i]} needs a value");
            switch (args[i])
            {
                case "--temperature" or "-t": options.Temperature = float.Parse(Value(), System.Globalization.CultureInfo.InvariantCulture); break;
                case "--tokens" or "-n": options.Tokens = int.Parse(Value()); break;
                case "--top-p": options.TopP = float.Parse(Value(), System.Globalization.CultureInfo.InvariantCulture); break;
                case "--penalty": options.Penalty = float.Parse(Value(), System.Globalization.CultureInfo.InvariantCulture); break;
                case "--no-cache": options.UseCache = false; break;
                case "--model" or "-m": options.Model = Value(); break;
                case "--seed": options.Seed = int.Parse(Value()); break;
                case "--k": options.K = int.Parse(Value()); break;
                case "--from": options.From = Value(); break;
                case "--to": options.To = Value(); break;
                case "--layer": options.Layer = int.Parse(Value()); break;
                case "--head": options.Head = int.Parse(Value()); break;
                case "--break": options.Break |= ParseBreak(Value()); break;
                default: rest.Add(args[i]); break;
            }
        }

        if (rest.Count > 0 && Commands.Contains(rest[0])) { options.Command = rest[0]; rest.RemoveAt(0); }
        if (rest.Count > 0) options.Text = string.Join(' ', rest);
        return options;
    }

    private static BreakIt ParseBreak(string value)
    {
        var result = BreakIt.None;
        foreach (var name in value.Split(','))
            result |= BreakItNames.ByName.TryGetValue(name.Trim(), out var flag)
                ? flag
                : throw new ArgumentException($"Unknown --break '{name}'. Try: {string.Join(", ", BreakItNames.ByName.Keys)}");
        return result;
    }
}
