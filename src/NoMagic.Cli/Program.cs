using System.Diagnostics;
using System.Text;
using NoMagic;

// Parse options → load what the command needs → run it. The demo itself is in Generator.cs.
Console.OutputEncoding = Encoding.UTF8;
var options = Options.Parse(args);
var weights = WeightsFolder.FindOrThrow(options.Model);

if (options.Command == "info") { Commands.Info(weights); return; }

var tokenizer = Tokenizer.Load(weights);
if (options.Command == "tokens") { Commands.Tokens(tokenizer, options.Text); return; }

var model = Gpt2.Load(weights, options.Break);
switch (options.Command)
{
    case "topk": Commands.TopK(model, tokenizer, options.Text, options.K); break;
    case "attention": Commands.Attention(model, tokenizer, options); break;
    default: Generate(); break;
}

void Generate()
{
    var rng = options.Seed is int seed ? new Random(seed) : new Random();
    var generator = new Generator(model, tokenizer, options.Temperature, rng);

    var clock = Stopwatch.StartNew();
    generator.Run(options.Text, options.Tokens);
    clock.Stop();

    Console.WriteLine();
    Console.Error.WriteLine($"\n[{options.Tokens} tokens in {clock.Elapsed.TotalSeconds:F1}s · " +
                            $"{options.Tokens / clock.Elapsed.TotalSeconds:F1} tok/s · " +
                            $"T={options.Temperature} · model={options.Model} · break={options.Break}]");
}
