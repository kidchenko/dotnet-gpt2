# No Magic: GPT-2 from scratch in C#

Code for Jose Barbosa's talk **"No Magic: Building GPT from Scratch in C#"** at .NET Conf Thailand 2026 (about 40 minutes).
The slides are already drafted. This repo is the code the talk shows, runs live and explains.

## The one rule: readable beats fast

The audience is .NET developers with no ML background. The code *is* the explanation.

- Pure C#, no ML frameworks. No TorchSharp, ML.NET, ONNX Runtime or Python at runtime.
- Plain `float[]` / `float[][]` and `for` loops. No clever abstractions, no generic tensor library.
- Each concept lives in a small, self-contained method that fits on a slide (around 15 lines).
- Comments explain *why*, in plain English, the way a speaker would say it.
- Names are plain English too: `tokenEmbeddings`, not `wte`; `AttentionNorm`, not `ln_1`; `Scale`/`Shift`, not gamma/beta.
  GPT-2's own short names appear only as tensor-name strings in `Gpt2.Load.cs`, with a comment saying what they mean.
- Speed only needs to be "fine for a live demo" (a few tokens per second). It runs on a MacBook M4 (ARM64).
  `System.Numerics.Tensors.TensorPrimitives.Dot` is the only acceptable speedup, and only if the loop version stays visible.
- Target: .NET 11 (`net11.0`, pinned in `global.json`), nullable enabled, no warnings (warnings are errors).

## The model: GPT-2 small (124M)

- Weights: Hugging Face `openai-community/gpt2`, files `model.safetensors`, `vocab.json`, `merges.txt`.
  Don't commit them. Use a download script, a `weights/` folder and `.gitignore`.
- Config: vocab 50,257 · context 1,024 · 768 numbers per token · 12 layers · 12 heads × 64.

## The talk's structure (the code should mirror it)

The running example sentence is "The cat sat …". Live generation uses English, because GPT-2 is mostly English. Thai is used only in the tokenizer segment.

1. **Next-token loop.** The whole model is `int NextToken(List<int> tokens)` wrapped in a loop that encodes, predicts, appends and prints.
2. **Tokens.** BPE tokenizer from `vocab.json` + `merges.txt`, written by hand (byte-level BPE, GPT-2's regex pre-split, byte-to-unicode map).
   Fallback if time runs short: `Microsoft.ML.Tokenizers`, used openly.
   It has to show the Thai-vs-English token count comparison.
3. **Embeddings.** `tokenEmbeddings[token] + positionEmbeddings[position]`.
4. **Attention.** A single-head `AttendAt(t, Q, K, V)` (causal, scaled by √64, softmax, weighted blend of V), then multi-head on top: 12 heads of 64, concatenated, then output projection.
5. **Block.** Pre-norm: `x = x + Attn(LN(x)); x = x + MLP(LN(x))`. The MLP is 768 → 3072 → 768 with GELU.
6. **Forward.** Embed → 12 blocks → final LayerNorm → logits = last hidden state · `tokenEmbeddings`ᵀ (weight tying).
7. **Sampling.** Logits ÷ temperature → softmax → weighted pick. Also top-k output, for the "guess the next word" slide.

### Draft method shapes from the slides (keep the code close to these)

```csharp
float[] AttendAt(int t, float[][] Q, float[][] K, float[][] V)
float[] Forward(int[] tokens)   // Embed, foreach block { Add(x, Attn(LN)), Add(x, Mlp(LN)) }, LN, Logits(x[^1])
int Sample(float[] logits, float temperature)
```

## Loading safetensors by hand

Format: 8-byte little-endian header length, then a JSON header (`dtype`, `shape`, `data_offsets` per tensor), then raw float32 bytes. Parse it ourselves with `BinaryReader` + `System.Text.Json`.

### Known traps

1. **Transposed weights.** GPT-2 uses Conv1D, so weights are stored as `[in, out]`.
2. **Packed QKV.** `h.N.attn.c_attn.weight` is `[768, 2304]`. Split it into Q, K and V of 768 each, then 12 heads × 64.
3. **Weight tying.** There's no `lm_head`. Logits reuse `tokenEmbeddings`.
4. **GELU.** Use the tanh approximation: `0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))`.
5. **Tensor names.** They have no `transformer.` prefix in this file (`wte.weight`, `h.0.ln_1.weight`, …). Check the header JSON.

## Correctness check (must do)

Keep a small offline Python script (`tools/reference.py`, using HF `transformers`) that prints logits for a fixed prompt.
A C# test compares the first few logits and has to match to about 4 decimal places. This is a slide in the talk.

## "Break it" switches (for the ablation slide)

Each switch is a flag or CLI option that changes the forward pass:
- No position embeddings
- Each token attends only to itself
- Only the first block
- Skip the MLPs
- Random weights

## Demo surfaces

- **CLI:** `dotnet run -- "The meaning of life is" --temperature 0.8 --tokens 40 [--break no-positions]`. Text streams out token by token.
- **Blazor visualizer (later milestone):** attention heatmap (pick layer and head), top-k next-token probabilities, temperature slider. All driven by the same C# model, in-process.

## Numbers the slides need (the code must make these easy to produce)

- Line count of the core model (the hook slide says "about [500] lines")
- GPT-2's top-3 next tokens and probabilities for "The cat sat on the"
- Token IDs for "The cat sat" (the draft slide says 464 / 3797 / 3332, which needs verifying)
- Character and token counts for "Hello, how are you?" vs "สวัสดีครับ คุณสบายดีไหม"
- Outputs at temperature 0.2 / 0.8 / 1.5 for the same prompt
- Output under each "break it" switch
- Python vs C# logits for the correctness slide
- An attention head where "it" attends to "animal" in "The animal didn't cross the street because it was too tired."

## Suggested layout

```
src/NoMagic/            core model: Tokenizer, SafeTensors, Gpt2 (Embed, Attention, Block, Mlp, LayerNorm), Sampler
src/NoMagic.Cli/        live demo + --break flags + stats commands (tokens, top-k)
src/NoMagic.Visualizer/ Blazor app (later)
tests/NoMagic.Tests/    tokenizer tests, logits vs reference
tools/                  download-weights script, reference.py
```

## Milestones

1. Safetensors loader + config, printing tensor names and shapes
2. Tokenizer (encode/decode round-trip, known IDs)
3. Forward pass → logits match the Python reference
4. Sampling + CLI live generation
5. Break-it switches + stats commands → fill the slide placeholders
6. Blazor visualizer
7. Pass to tighten readability for slides (method length, comments, naming)
