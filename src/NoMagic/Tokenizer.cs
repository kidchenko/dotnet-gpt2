using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace NoMagic;

/// <summary>
/// GPT-2's byte-level BPE tokenizer, written by hand.
/// Text → UTF-8 bytes → printable characters → merge frequent pairs → token IDs.
/// </summary>
public sealed partial class Tokenizer
{
    // GPT-2 first chops text into "words": contractions, letters, numbers, punctuation, spaces.
    // A leading space sticks to the word after it, which is why " cat" and "cat" are different tokens.
    [GeneratedRegex(@"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+")]
    private static partial Regex PreSplit();

    private static readonly char[] ByteToChar = BuildByteToChar();
    private static readonly Dictionary<char, byte> CharToByte =
        Enumerable.Range(0, 256).ToDictionary(b => ByteToChar[b], b => (byte)b);

    private readonly Dictionary<string, int> _idOf;       // "Ġcat" → 3797
    private readonly string[] _pieceOf;                   // 3797 → "Ġcat"
    private readonly Dictionary<(string, string), int> _mergeRank; // lower rank = merge first

    private Tokenizer(Dictionary<string, int> idOf, Dictionary<(string, string), int> mergeRank)
    {
        _idOf = idOf;
        _mergeRank = mergeRank;
        _pieceOf = new string[idOf.Count];
        foreach (var (piece, id) in idOf) _pieceOf[id] = piece;
    }

    public int VocabSize => _pieceOf.Length;

    public static Tokenizer Load(string vocabJsonPath, string mergesTxtPath)
    {
        var idOf = JsonSerializer.Deserialize<Dictionary<string, int>>(File.ReadAllText(vocabJsonPath))!;

        // merges.txt: one pair per line, most frequent first. Line 1 is a "#version" comment.
        var mergeRank = new Dictionary<(string, string), int>();
        foreach (var line in File.ReadLines(mergesTxtPath).Skip(1))
        {
            var parts = line.Split(' ');
            if (parts.Length == 2) mergeRank[(parts[0], parts[1])] = mergeRank.Count;
        }
        return new Tokenizer(idOf, mergeRank);
    }

    public static Tokenizer Load(WeightsFolder weights) => Load(weights.VocabJson, weights.MergesTxt);

    public List<int> Encode(string text)
    {
        var ids = new List<int>();
        foreach (Match word in PreSplit().Matches(text))
        {
            // Bytes, not characters: any language, emoji or binary junk can be tokenized.
            var bytes = Encoding.UTF8.GetBytes(word.Value);
            var printable = new string(bytes.Select(b => ByteToChar[b]).ToArray());

            foreach (var piece in Bpe(printable))
                ids.Add(_idOf[piece]);
        }
        return ids;
    }

    public string Decode(IEnumerable<int> ids)
    {
        var bytes = ids.SelectMany(id => _pieceOf[id]).Select(c => CharToByte[c]).ToArray();
        return Encoding.UTF8.GetString(bytes);
    }

    public string Decode(int id) => Decode([id]);

    /// <summary>The raw vocabulary entry, e.g. "Ġcat" (Ġ is how GPT-2 writes a space).</summary>
    public string Piece(int id) => _pieceOf[id];

    /// <summary>
    /// Byte-pair encoding: start from single characters, then keep gluing together
    /// the neighbouring pair that was most common in GPT-2's training text.
    /// </summary>
    private List<string> Bpe(string word)
    {
        var parts = word.Select(c => c.ToString()).ToList();
        while (parts.Count > 1)
        {
            int best = -1, bestRank = int.MaxValue;
            for (int i = 0; i < parts.Count - 1; i++)
            {
                if (_mergeRank.TryGetValue((parts[i], parts[i + 1]), out int rank) && rank < bestRank)
                    (best, bestRank) = (i, rank);
            }
            if (best < 0) break; // no known pair left: we're done

            parts[best] += parts[best + 1];
            parts.RemoveAt(best + 1);
        }
        return parts;
    }

    /// <summary>
    /// Maps each of the 256 byte values to a visible character, so the vocabulary never
    /// contains raw spaces or control codes. Printable bytes map to themselves;
    /// the rest are shifted up past 255 (that's why a space shows up as "Ġ").
    /// </summary>
    private static char[] BuildByteToChar()
    {
        var map = new char[256];
        int shifted = 0;
        for (int b = 0; b < 256; b++)
        {
            bool printable = (b >= '!' && b <= '~') || (b >= '¡' && b <= '¬') || (b >= '®' && b <= 'ÿ');
            map[b] = printable ? (char)b : (char)(256 + shifted++);
        }
        return map;
    }
}
