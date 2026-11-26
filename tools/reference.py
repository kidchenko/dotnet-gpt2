"""Reference logits from Hugging Face transformers, for the correctness slide.

    python3 -m venv tools/.venv && tools/.venv/bin/pip install torch transformers
    tools/.venv/bin/python tools/reference.py

Writes tests/NoMagic.Tests/reference-logits.json, which LogitsTests compares against.
The first run downloads GPT-2 into the Hugging Face cache; after that it works offline.
"""
import json
import pathlib

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROMPTS = ["The cat sat on the", "The meaning of life is"]
FIRST_N = 10

model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()
tokenizer = GPT2TokenizerFast.from_pretrained("openai-community/gpt2")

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

out = ROOT / "tests" / "NoMagic.Tests" / "reference-logits.json"
out.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n")
print(f"wrote {out.relative_to(ROOT)}")
