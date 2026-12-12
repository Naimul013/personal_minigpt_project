"""The correctness proof: my GPT reproduces HuggingFace's GPT-2 logits."""

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from hf_compat import from_hf_model, from_pretrained_hf

def test_random_tiny_gpt2_parity():
    """No download needed: random-init HF model, copy weights, compare logits."""
    hf_cfg = GPT2Config(n_layer=3, n_head=4, n_embd=64, vocab_size=120, n_positions=48)
    hf_model = GPT2LMHeadModel(hf_cfg).eval()
    my_model = from_hf_model(hf_model)
    x = torch.randint(0, 120, (2,30))
    with torch.no_grad():
        hf_logits = hf_model(x).logits
        my_logits = my_model(x)[0]
    assert torch.allclose(hf_logits, my_logits, atol= 1e-4), (hf_logits - my_logits).abs().max()


@pytest.mark.network
def test_gpt2_124m_parity():
    hf = GPT2LMHeadModel.from_pretrained('gpt2').eval()
    my = from_pretrained_hf('gpt2')
    x = torch.randint(0, 50257, (1,64))
    with torch.no_grad():
        assert torch.allclose(hf(x).logits, my(x)[0], atol = 1e-3)