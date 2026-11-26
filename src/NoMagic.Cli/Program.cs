using System.Diagnostics;
using System.Text;
using NoMagic;

Console.OutputEncoding = Encoding.UTF8;
var options = Options.Parse(args);
var weights = WeightsFolder.FindOrThrow();
var tokenizer = Tokenizer.Load(weights);

switch (options.Command)
{
    case "info": Commands.Info(weights); return;
    case "tokens": Commands.Tokens(tokenizer, options.Text); return;
}

var model = Gpt2.Load(weights, randomWeights: options.Break.HasFlag(BreakIt.RandomWeights));
model.Break = options.Break;

switch (options.Command)
{
    case "topk": Commands.TopK(model, tokenizer, options.Text, options.K); return;
    case "attention": Commands.Attention(model, tokenizer, options); return;
}

// ── The whole demo: encode, predict, append, print. Repeat. ─────────────────────────
var rng = options.Seed is int seed ? new Random(seed) : new Random();

int NextToken(List<int> tokens)
{
    var context = tokens.TakeLast(model.Config.ContextLength).ToArray(); // GPT-2 sees at most 1,024 tokens
    float[] logits = model.Forward(context);
    return Sampler.Sample(logits, options.Temperature, rng);
}

List<int> tokens = tokenizer.Encode(options.Text);
Console.Write(options.Text);

var clock = Stopwatch.StartNew();
for (int i = 0; i < options.Tokens; i++)
{
    int next = NextToken(tokens);
    tokens.Add(next);
    Console.Write(tokenizer.Decode(next));
}

Console.WriteLine();
Console.Error.WriteLine($"\n[{options.Tokens} tokens in {clock.Elapsed.TotalSeconds:F1}s · " +
                        $"{options.Tokens / clock.Elapsed.TotalSeconds:F1} tok/s · T={options.Temperature} · break={options.Break}]");
