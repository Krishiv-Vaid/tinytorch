#!/usr/bin/env python3
"""Runs a Hugging Face model in PyTorch and stores what TinyTorch must reproduce:
token ids for tricky text, logits, loss, parameter gradients and a greedy
continuation. Read by tests/reference_check.cpp.

  python tools/make_reference.py MODEL_DIR      # writes MODEL_DIR/reference.safetensors
Needs torch, transformers and safetensors.
"""
import os
import random
import sys
import unicodedata

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

d = sys.argv[1]
torch.manual_seed(0)
model = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, attn_implementation="eager").eval()
gpt2 = model.config.model_type == "gpt2"
out = {}

has_bpe = os.path.exists(os.path.join(d, "merges.txt"))
if has_bpe:
    if os.path.exists(os.path.join(d, "tokenizer.json")):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
        encode = lambda s: tok.encode(s, add_special_tokens=False).ids
    else:
        from transformers import GPT2Tokenizer
        tok = GPT2Tokenizer(os.path.join(d, "vocab.json"), os.path.join(d, "merges.txt"))
        encode = lambda s: tok(s)["input_ids"]
    texts = [
        "Hello, world! I'll say it's 12345 o'clock; they've gone.",
        "  leading,   multiple   spaces \n\n\t tabs\r\n and trailing   ",
        "Größe façade naïve — “quotes” … 東京タワー Привет мир שלום مرحبا नमस्ते 한국어 🙂👩‍👩‍👧 ½ ² Ⅷ ١٢٣",
        "def f(x):\n    return x**2 + 1  # comment\n\n\nclass A:\n\tpass\n",
        "\u00a0nbsp\u3000ideographic\u2028line sep \u200bzero width",
    ]
    rng = random.Random(0)  # assigned code points from everywhere, mixed with ASCII
    pool = [chr(c) for c in range(1, 0x30000) if unicodedata.category(chr(c)) not in ("Cn", "Cs", "Co")]
    for _ in range(200):
        texts.append("".join(rng.choice(pool) if rng.random() < 0.4 else rng.choice(" ab1'.\n") for _ in range(40)))
    for i, t in enumerate(texts):
        out[f"text.{i}"] = torch.tensor(list(t.encode()), dtype=torch.uint8)
        out[f"ids.{i}"] = torch.tensor(encode(t), dtype=torch.int32)
    prompt = encode("The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is")
else:
    prompt = [1, 9038, 2501, 263, 931, 29892]

x = torch.tensor([prompt + [(i * 7919) % model.config.vocab_size for i in range(48 - len(prompt))]] * 1)
r = model(x, labels=x)
out["input"] = x[0].to(torch.int32)
out["logits"] = r.logits[0].detach().contiguous()
out["loss"] = r.loss.detach().reshape(1)
r.loss.backward()
sd = dict(model.named_parameters())
names = (["transformer.wte.weight", "transformer.wpe.weight", "transformer.h.0.attn.c_attn.weight", "transformer.h.5.mlp.c_fc.weight",
          "transformer.h.0.ln_1.weight", "transformer.ln_f.bias"] if gpt2 else
         ["model.embed_tokens.weight", "model.layers.0.self_attn.k_proj.weight", "model.layers.3.mlp.gate_proj.weight",
          "model.layers.0.input_layernorm.weight", "model.norm.weight"])
for n in names:
    out["grad." + n] = sd[n].grad.contiguous().clone()
with torch.no_grad():
    g = model.generate(torch.tensor([prompt]), attention_mask=torch.ones(1, len(prompt)), max_new_tokens=32, do_sample=False,
                       eos_token_id=None, pad_token_id=0)
out["prompt"] = torch.tensor(prompt, dtype=torch.int32)
out["greedy"] = g[0, len(prompt):].to(torch.int32).contiguous()
save_file(out, os.path.join(d, "reference.safetensors"))
print(f"{d}: {len(out)} reference tensors, loss {r.loss.item():.6f}")
