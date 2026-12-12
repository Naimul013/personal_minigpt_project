# MiniGPT Lab

GPT-2 built from scratch in PyTorch, **verified against HuggingFace**, trained on free Kaggle GPUs, upgraded with
modern techniques (RoPE / RMSNorm / SwiGLU) with a proper ablation study, extended with a hand-written LoRA, and
explorable in a live web app.


## What's inside

| Piece  | Where  | Why it matters  |
| ---  | --- | --- |
| Configuration | `src/config.py` | To change config only needs to change this file |
| GPT -2 Decoder only transformer | `src/models.py` | pre-LN, causal attention, tied embeddings, GPT-2 init |