"""Reference logits from Hugging Face transformers, for the correctness slide.

    python3 -m venv tools/.venv && tools/.venv/bin/pip install torch transformers
    tools/.venv/bin/python tools/reference.py            # GPT-2 small
    tools/.venv/bin/python tools/reference.py medium     # GPT-2 medium

Writes tests/NoMagic.Tests/reference-logits.json (or reference-logits-medium.json), which LogitsTests compares against.
Small comes from the Hugging Face cache (downloaded on the first run). Medium is built from the same
weights/gpt2-medium/model.safetensors file the C# code reads, so there's no second 1.5 GB download.
"""
import json
import re
import pathlib
import sys

import torch
from safetensors.torch import load_file
from transformers import GPT2Config, GPT2LMHeadModel, GPT2TokenizerFast

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROMPTS = ["The cat sat on the", "The meaning of life is"]
FIRST_N = 10
SIZE = sys.argv[1] if len(sys.argv) > 1 else "small"

tokenizer = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")  # every GPT-2 size shares it
if SIZE == "small":
    model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()
    out_name = "reference-logits.json"
elif SIZE == "medium":
    model = GPT2LMHeadModel(GPT2Config(n_embd=1024, n_layer=24, n_head=16)).eval()
    weights = load_file(str(ROOT / "weights" / "gpt2-medium" / "model.safetensors"))
    # "h.N.attn.bias" is the causal mask, not a weight (careful: "h.N.attn.c_attn.bias" IS a weight)
    weights = {k: v for k, v in weights.items() if not re.fullmatch(r"h\.\d+\.attn\.bias", k)}
    model.transformer.load_state_dict(weights, strict=True)
    model.tie_weights()  # logits reuse the token embeddings, like the C# code
    out_name = "reference-logits-medium.json"
else:
    sys.exit(f"Unknown size {SIZE!r}. Use: small, medium")

cases = []
for prompt in PROMPTS:
    ids = tokenizer.encode(prompt)
    with torch.no_grad():
        logits = model(torch.tensor([ids])).logits[0, -1]
    top = torch.topk(torch.softmax(logits, -1), 3)
    cases.append({
        "prompt": prompt,
        "tokens": ids,
        "first_logits": [round(x, 6) for x in logits[:FIRST_N].tolist()],
        "argmax": int(logits.argmax()),
        "top3": [[tokenizer.decode(int(i)), round(float(p), 6)] for p, i in zip(top.values, top.indices)],
    })
    print(f"{prompt!r} tokens={ids}")
    print(f"  first logits: {cases[-1]['first_logits'][:5]}")
    print(f"  top-3: {cases[-1]['top3']}")

out = ROOT / "tests" / "NoMagic.Tests" / out_name
out.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n")
print(f"wrote {out.relative_to(ROOT)}")
