namespace NoMagic;

/// <summary>Turns the model's 50,257 scores into one chosen token.</summary>
public static class Sampler
{
    /// <summary>
    /// Divide by temperature, softmax, then roll a weighted die.
    /// A low temperature keeps picking the safe favourite, so the text repeats itself.
    /// A high temperature gives unlikely tokens a real chance, and the text drifts into nonsense.
    /// </summary>
    public static int Sample(float[] logits, float temperature, Random rng, float topP = 1f)
    {
        var scaled = new float[logits.Length];      // a copy: the caller's logits stay untouched
        for (int i = 0; i < logits.Length; i++)
            scaled[i] = logits[i] / temperature;    // below 1 sharpens, above 1 flattens
        float[] probs = Gpt2.Softmax(scaled);       // scores become probabilities
        return PickWeighted(TopP(probs, topP), rng); // drop the long tail, then roll a weighted die
    }

    /// <summary>
    /// Top-p ("nucleus") sampling: keep the most likely tokens until together they cover p of the probability,
    /// and drop the rest. 50,000 unlikely tokens add up to a real chance of nonsense; this removes them.
    /// p = 1 keeps everything (off). p = 0.9 is a common setting.
    /// </summary>
    public static float[] TopP(float[] probs, float p)
    {
        if (p >= 1) return probs;
        int[] byLikelihood = Enumerable.Range(0, probs.Length).OrderByDescending(token => probs[token]).ToArray();
        var kept = new float[probs.Length];
        float total = 0;
        foreach (int token in byLikelihood)
        {
            kept[token] = probs[token];
            total += probs[token];
            if (total >= p) break;                   // enough: everything after this is the tail
        }
        for (int token = 0; token < kept.Length; token++) kept[token] /= total; // add up to 1 again
        return kept;
    }

    /// <summary>
    /// Repetition penalty: make every token already in the text less likely, so the model stops looping.
    /// Positive scores are divided by the penalty and negative ones multiplied, so both move down.
    /// 1 = off. 1.2 to 1.3 is a common setting.
    /// </summary>
    public static float[] PenalizeRepeats(float[] logits, IEnumerable<int> alreadyUsed, float penalty)
    {
        if (penalty == 1f) return logits;
        var result = (float[])logits.Clone();
        foreach (int token in alreadyUsed.Distinct())
            result[token] = result[token] > 0 ? result[token] / penalty : result[token] * penalty;
        return result;
    }

    /// <summary>
    /// Picture the probabilities laid end to end on a ruler from 0 to 1.
    /// Throw a dart at the ruler: likely tokens have wide slots, so they get hit more often.
    /// </summary>
    public static int PickWeighted(float[] probs, Random rng)
    {
        float roll = rng.NextSingle(), running = 0;  // where the dart lands, between 0 and 1
        for (int token = 0; token < probs.Length; token++)
        {
            running += probs[token];                 // walk along the slots...
            if (roll < running) return token;        // ...until we reach the dart
        }
        return probs.Length - 1;                     // rounding can leave a sliver at the end
    }

    /// <summary>Temperature 0 means "no dice": always take the single most likely token.</summary>
    public static int Choose(float[] logits, float temperature, Random rng, float topP = 1f) =>
        temperature <= 0 ? ArgMax(logits) : Sample(logits, temperature, rng, topP);

    /// <summary>The index of the highest score (the first one, if there's a tie).</summary>
    public static int ArgMax(float[] scores)
    {
        int best = 0;
        for (int i = 1; i < scores.Length; i++)
            if (scores[i] > scores[best]) best = i;
        return best;
    }

    /// <summary>The k most likely next tokens with their probabilities: the "guess the next word" slide.</summary>
    public static (int Token, float Probability)[] TopK(float[] logits, int k)
    {
        float[] probs = Gpt2.Softmax(logits);
        return probs
            .Select((probability, token) => (Token: token, Probability: probability))
            .OrderByDescending(x => x.Probability)
            .Take(k)
            .ToArray();
    }
}

/// <summary>How to pick the next token. The defaults are plain temperature sampling: top-p and the penalty are off.</summary>
public sealed record SamplingSettings(float Temperature = 0.8f, float TopP = 1f, float RepetitionPenalty = 1f)
{
    /// <summary>Penalize repeats, then pick with temperature and top-p.</summary>
    public int Choose(float[] logits, IEnumerable<int> tokensSoFar, Random rng) =>
        Sampler.Choose(Sampler.PenalizeRepeats(logits, tokensSoFar, RepetitionPenalty), Temperature, rng, TopP);

    public override string ToString() => $"T={Temperature} · top-p={TopP} · penalty={RepetitionPenalty}";
}
