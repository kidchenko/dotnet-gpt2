# No Magic: GPT-2 from scratch in C#

Code for the talk **"No Magic: Building GPT from Scratch in C#"** (.NET Conf Thailand 2026).

GPT-2 small (124M), written in plain C#. It uses `float[]` arrays and `for` loops, with no ML framework.
It loads OpenAI's real weights and matches Hugging Face's logits to 4 decimal places.

## Run it

```bash
./tools/download-weights.sh            # ~550 MB into weights/ (not committed)
cd src/NoMagic.Cli
dotnet run -c Release -- "The meaning of life is" --temperature 0.8 --tokens 40
```

Requires the .NET 11 SDK (see `global.json`).

To try GPT-2 medium (355M), run `./tools/download-weights.sh medium` (about 1.5 GB, into `weights/gpt2-medium/`)
and add `--model medium` to any command. It's the same code with bigger numbers, and its logits are checked
against PyTorch the same way as small's.

### Commands

| Command | What it shows |
|---|---|
| `dotnet run -c Release -- "prompt" [-t 0.8] [-n 40] [--seed 1]` | Live generation, streamed token by token |
| `... --top-p 0.9 --penalty 1.3` | Better sampling: top-p cuts the long tail of unlikely tokens, the repetition penalty stops loops (both off by default) |
| `... --model medium` | GPT-2 medium (355M) instead of small (124M) |
| `... --no-cache` | Turn the KV cache off: re-read the whole text for every token (same text, much slower) |
| `... --break no-positions,self-only,first-block,no-mlp,random-weights` | The "break it" ablations (combinable) |
| `... tokens "สวัสดีครับ คุณสบายดีไหม"` | Token IDs, pieces, and character vs token counts |
| `... topk "The cat sat on the" --k 3` | The top-k next-token guesses |
| `... attention "<sentence>" --from it --to animal` | Ranks every head (144 in small) by how much `it` looks at `animal` |
| `... attention "<sentence>" --from it --layer 4 --head 3` | One head's attention row |
| `... info` | Every tensor in `model.safetensors` with its shape |

### Speed

Tokens per second on a MacBook M4, CPU only (best of 3, prompt "The meaning of life is"):

| Model | KV cache, 40 tokens | KV cache, 200 tokens | no cache, 40 tokens | no cache, 200 tokens |
|---|---|---|---|---|
| small (124M) | 112 | 107 | 16 | 3.7 |
| medium (355M) | 41 | 42 | 4.7 | 1.0 |

Three things make it fast, and none of them changes the text it writes (the tests check this):

- **KV cache** (`Gpt2.KvCache.cs`): each token's keys and values are kept, so every new token runs through the
  model on its own instead of re-reading the whole text. Without it, the cost per token grows with the text.
- **All cores, even for one token**: `Linear` and `Logits` share their rows out across the CPU cores with `Parallel.For`.
- **No JIT warm-up**: `<TieredCompilation>false</TieredCompilation>` in `Directory.Build.props`. By default .NET starts
  with quick, unoptimized code and upgrades hot methods later, which made the first ~40 tokens about 4 times slower.

The plain `Forward(int[] tokens)` is still there as the readable version. `Forward(newTokens, cache)` is the fast path.

## The visualizer

A Blazor Server app with four pages: token embeddings, the attention heatmap, the next-word guesses, and generation with a
temperature slider. It runs the same `NoMagic` model in the same process (no API, no JavaScript charting library).

### Run it

1. Install the [.NET 11 SDK](https://dotnet.microsoft.com/download/dotnet/11.0) and check it with `dotnet --version`
   (11.0.100 or later).
2. Download the weights once, from the repo root (about 550 MB, saved in `weights/`):

   ```bash
   ./tools/download-weights.sh
   ```

3. Start the visualizer, also from the repo root:

   ```bash
   dotnet run -c Release --project src/NoMagic.Visualizer
   ```

4. Open **http://localhost:5190**. The **model** menu at the top right switches every page between small and
   medium (medium is listed once `./tools/download-weights.sh medium` has run). To start with medium, run
   `dotnet run -c Release --project src/NoMagic.Visualizer -- --model medium`.
   The weights take a few seconds to load, and the page says
   "Loading weights…" until they're ready. Press `Ctrl+C` in the terminal to stop it.

Use `-c Release`: a Debug build works, but generation is a lot slower.

| Page | What it shows |
|---|---|
| `/embeddings` | Every token as 768 numbers: what it is (`tokenEmbeddings`) + where it is (`positionEmbeddings`) = what block 0 receives, drawn as grids. Next to them, the tokens with the most similar numbers (`' Bangkok'` → `' Thailand'`) and a compare box |
| `/attention` | Token × token heatmap for any layer and head (0 to 11). Click a row to see that token's weights as bars. "Find heads" ranks all 144 heads by how much `from` looks at `to` (try `it` → `animal`: layer 4, head 3). |
| `/next-word` | The top-k next-token guesses with their probabilities (`The cat sat on the`). Click a guess, or "Take the top guess", to append it and guess again: the generation loop, one step at a time |
| `/generate` | Live generation, streamed token by token, with a temperature slider (0.1 to 2.0), top-p and repetition penalty sliders, and a seed. "Compare 0.2 · 0.8 · 1.5" writes three stories side by side with the same seed |

Every page has a "How to read this" box below the main panel that explains it in plain English.
All browser tabs share one model and take turns using it.

### If something goes wrong

| Problem | Fix |
|---|---|
| The page says the weights weren't found | Run `./tools/download-weights.sh`, or point `NOMAGIC_WEIGHTS` at a folder with `model.safetensors`, `vocab.json` and `merges.txt`. Then restart. |
| `A compatible .NET SDK was not found` | Install the .NET 11 SDK. The version is pinned in `global.json`. |
| Port 5190 is already in use | Run on another port: `dotnet run -c Release --project src/NoMagic.Visualizer --urls http://localhost:5200` |
| Projector screen | Zoom the browser (`Cmd/Ctrl +`). The heatmap resizes to fit the window. |

## Where things are

```
src/NoMagic/
  SafeTensors.cs        reads the weights file by hand (BinaryReader + System.Text.Json)
  Tokenizer.cs          byte-level BPE: regex pre-split, byte→unicode map, merges
  Gpt2.cs               Forward, Embed, Logits (weight tying)
  Gpt2.Attention.cs     AttendAt (single head) and multi-head Attention
  Gpt2.Block.cs         Mlp, GELU, LayerNorm
  Gpt2.Math.cs          Dot (loop + SIMD), Linear, Add, Softmax
  Gpt2.Load.cs          weight loading: Conv1D transpose, packed QKV split
  Gpt2.KvCache.cs       the KV cache: Forward for new tokens only, and CachedForward for generation loops
  Sampler.cs            temperature, top-p, repetition penalty, and top-k
src/NoMagic.Cli/        the live demo and the slide-number commands
src/NoMagic.Visualizer/ Blazor Server app: attention heatmap, next-word guesses, temperature slider
tests/NoMagic.Tests/    tokenizer tests and the logits-vs-Python check
tools/                  download-weights.sh, reference.py, numbers.sh
presentation/           the slide deck (.pptx) and its PDF export
docs/numbers.md         every number the slides use, with the command that produced it
```

## Correctness check

```bash
python3 -m venv tools/.venv && tools/.venv/bin/pip install torch transformers
tools/.venv/bin/python tools/reference.py          # writes tests/NoMagic.Tests/reference-logits.json
tools/.venv/bin/python tools/reference.py medium   # and reference-logits-medium.json, from weights/gpt2-medium/
dotnet test -c Release
```
