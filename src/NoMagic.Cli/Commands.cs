using System.Globalization;
using NoMagic;

/// <summary>The "numbers for the slides" commands.</summary>
static class Commands
{
    /// <summary>Milestone 1: every tensor in the file, with its shape.</summary>
    public static void Info(WeightsFolder weights)
    {
        var file = SafeTensors.Open(weights.Model);
        long total = 0;
        foreach (var tensor in file.Tensors.Values.OrderBy(t => t.Start))
        {
            long count = tensor.Shape.Aggregate(1L, (a, b) => a * b);
            if (!tensor.Name.EndsWith(".attn.bias")) total += count; // attn.bias is a stored causal mask, not a weight
            Console.WriteLine($"{tensor.Name,-28} {tensor.DType}  [{string.Join(", ", tensor.Shape)}]");
        }
        Console.WriteLine($"\n{file.Tensors.Count} tensors · {total:N0} parameters");
    }

    /// <summary>Token IDs and pieces for a text, plus character vs token counts (the Thai slide).</summary>
    public static void Tokens(Tokenizer tokenizer, string text)
    {
        var ids = tokenizer.Encode(text);
        Console.WriteLine($"\"{text}\"");
        Console.WriteLine($"{text.EnumerateRunes().Count()} characters ({new StringInfo(text).LengthInTextElements} as you see them) → {ids.Count} tokens\n");
        foreach (var id in ids)
            Console.WriteLine($"{id,6}  {Show(tokenizer.Decode(id)),-14} {tokenizer.Piece(id)}");
    }

    /// <summary>The model's top-k guesses for the next token.</summary>
    public static void TopK(Gpt2 model, Tokenizer tokenizer, string text, int k)
    {
        var logits = model.Forward(tokenizer.Encode(text).ToArray());
        Console.WriteLine($"\"{text}\" →");
        foreach (var (token, probability) in Sampler.TopK(logits, k))
            Console.WriteLine($"  {Show(tokenizer.Decode(token)),-14} {probability,7:P1}  {Bar(probability)}");
    }

    /// <summary>
    /// Attention patterns. With --from and --to: rank all 144 heads by how much "from" looks at "to".
    /// With --from, --layer and --head: show where "from" looks in that one head.
    /// </summary>
    public static void Attention(Gpt2 model, Tokenizer tokenizer, Options options)
    {
        var ids = tokenizer.Encode(options.Text);

        // maps[layer][head][query] = how much that query token looked at each token before it
        var maps = new float[model.Config.Layers][][][];
        for (int l = 0; l < maps.Length; l++)
        {
            maps[l] = new float[model.Config.Heads][][];
            for (int h = 0; h < maps[l].Length; h++) maps[l][h] = new float[ids.Count][];
        }
        model.OnAttention = (layer, head, t, weights) => maps[layer][head][t] = weights;
        model.Forward(ids.ToArray());
        model.OnAttention = null;
        var words = ids.Select(id => tokenizer.Decode(id).Trim()).ToList();

        int query = options.From is null ? ids.Count - 1 : FindWord(words, options.From);

        if (options.Layer is int layer && options.Head is int head)
        {
            Console.WriteLine($"Layer {layer}, head {head}: where does \"{words[query]}\" look?\n");
            var row = maps[layer][head][query];
            for (int j = 0; j < row.Length; j++)
                Console.WriteLine($"  {words[j],-12} {row[j],6:P1}  {Bar(row[j])}");
            return;
        }

        if (options.To is null) throw new ArgumentException("attention needs --to <word>, or --layer and --head");
        int key = FindWord(words, options.To);
        var ranked = from l in Enumerable.Range(0, maps.Length)
                     from h in Enumerable.Range(0, maps[l].Length)
                     orderby maps[l][h][query][key] descending
                     select (Layer: l, Head: h, Weight: maps[l][h][query][key]);

        Console.WriteLine($"Heads where \"{words[query]}\" attends most to \"{words[key]}\":\n");
        foreach (var (l, h, w) in ranked.Take(options.K))
            Console.WriteLine($"  layer {l,2} head {h,2}  {w,6:P1}  {Bar(w)}");
    }

    private static int FindWord(List<string> words, string word)
    {
        int index = words.FindIndex(w => w.Equals(word, StringComparison.OrdinalIgnoreCase));
        return index >= 0 ? index : throw new ArgumentException($"\"{word}\" is not a single token in this text: {string.Join(" | ", words)}");
    }

    private static string Show(string piece) => "'" + piece.Replace("\n", "\\n") + "'";

    private static string Bar(float probability) => new('█', (int)MathF.Round(probability * 30));
}
