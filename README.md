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

### Commands

| Command | What it shows |
|---|---|
| `dotnet run -c Release -- "prompt" [-t 0.8] [-n 40] [--seed 1]` | Live generation, streamed token by token |
| `... --break no-positions,self-only,first-block,no-mlp,random-weights` | The "break it" ablations (combinable) |
| `... tokens "สวัสดีครับ คุณสบายดีไหม"` | Token IDs, pieces, and character vs token counts |
| `... topk "The cat sat on the" --k 3` | The top-k next-token guesses |
| `... attention "<sentence>" --from it --to animal` | Ranks all 144 heads by how much `it` looks at `animal` |
| `... attention "<sentence>" --from it --layer 4 --head 3` | One head's attention row |
| `... info` | Every tensor in `model.safetensors` with its shape |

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
  Sampler.cs            temperature sampling and top-k
src/NoMagic.Cli/        the live demo and the slide-number commands
tests/NoMagic.Tests/    tokenizer tests and the logits-vs-Python check
tools/                  download-weights.sh, reference.py
```

## Correctness check

```bash
python3 -m venv tools/.venv && tools/.venv/bin/pip install torch transformers
tools/.venv/bin/python tools/reference.py   # writes tests/NoMagic.Tests/reference-logits.json
dotnet test -c Release
```
