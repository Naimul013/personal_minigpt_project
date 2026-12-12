"""Load HuggingFace GPT-2 weights into our GPT. This is the correctness proof for the model."""

from __future__ import annotations

import torch

from config import GPTConfig
from model import GPT
from transformers import GPT2LMHeadModel

_TRANSPOSED = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")

def config_from_hf(hf_config) -> GPTConfig:
    return GPTConfig(
        vocab_size= hf_config.vocab_size,
        block_size= hf_config.n_positions,
        n_layer= hf_config.n_layer,
        n_head= hf_config.n_head,
        n_embd= hf_config.n_embd,
        dropout= 0.0,
        bias= True,
        pos_emb= 'learned',
        mlp= 'gelu',
        tie_weights= True,
    )

@torch.no_grad()
def from_hf_model(hf_model)-> GPT:
    """Copy weights from a transformers GPT2LMHeadModel (HF stores Linear weights transposed)."""
    cfg = config_from_hf(hf_model.config)
    model = GPT(cfg)
    sd, hf_sd = model.state_dict(), hf_model.state_dict()
    for k, v in sd.items():
        hf_src = hf_sd[k]   # take the tensor of hf_sd
        if k.endswith(_TRANSPOSED):
            hf_src = hf_src.t() # do transpose
        assert hf_src.shape == v.shape, f"shape mismatch for {k}: {tuple(hf_src.shape)} vs {tuple(v.shape)}"
        v.copy_(hf_src)  # copy v random values with hf_src tesor value
    return model.eval()

def from_pretrained_hf(name: str = 'gpt2') -> GPT:
    """name: gpt2 (124M) | gpt2-medium | gpt2-large | gpt2-xl"""
    return from_hf_model(GPT2LMHeadModel.from_pretrained(name).eval())
    
