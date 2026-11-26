namespace NoMagic;

/// <summary>Turns the model's 50,257 scores into one chosen token.</summary>
public static class Sampler
{
    /// <summary>
    /// Divide by temperature, softmax, then roll a weighted die.
    /// Low temperature → sharp, safe, repetitive. High temperature → flat, surprising, chaotic.
    /// </summary>
    public static int Sample(float[] logits, float temperature, Random rng)
    {
        if (temperature <= 0) return Array.IndexOf(logits, logits.Max()); // 0 = always pick the top token

        float[] probs = Gpt2.Softmax(logits.Select(l => l / temperature).ToArray());

        float roll = rng.NextSingle(), running = 0;
        for (int token = 0; token < probs.Length; token++)
        {
            running += probs[token];
            if (roll < running) return token;
        }
        return probs.Length - 1; // rounding left a sliver at the end
    }

    /// <summary>The k most likely next tokens with their probabilities: the "guess the next word" slide.</summary>
    public static (int Token, float Probability)[] TopK(float[] logits, int k)
    {
        float[] probs = Gpt2.Softmax(logits);
        return probs
            .Select((p, token) => (Token: token, Probability: p))
            .OrderByDescending(x => x.Probability)
            .Take(k)
            .ToArray();
    }
}
