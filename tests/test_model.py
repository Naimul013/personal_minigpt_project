# test_model
import dataclasses
import math

import torch

from model import GPT
import pytest
from config import GPTConfig

@pytest.fixture
def cfg():
    return GPTConfig(
        vocab_size=97,
        n_layer=2,
        n_head=2,
        n_embd=32,
        block_size=64,
    )

def tests_shapes(cfg):
    m = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (3,16))
    logits, loss, presents = m(x, x) # input, target of gpt forward
    assert logits.shape == (3,16, cfg.vocab_size)
    assert presents is None and loss.ndim == 0  # presents cache is disabled , loss is scaler so dim = 0

def test_initial_loss_is_log_vocab(cfg):
    m = GPT(dataclasses.replace(cfg, tie_weights = False)) # # untied head: with tied embeddings a tiny d_model makes init logits correlate with the input
    x = torch.randint(0, cfg.vocab_size, (4,16))
    assert abs(m(x,x)[1].item() - math.log(cfg.vocab_size)) < 0.5

def test_causality(cfg):
    '''Changing a future token must not change earlier logits.'''
    m = GPT(cfg).eval() # dropout is off , so two forward pass can be compared without dropout manipulating the result
    x = torch.randint(0, cfg.vocab_size, (1,20))
    y = x.clone()
    y[0,12:] = (y[0,12:] + 1) % cfg.vocab_size # increasing +1 might come out with tokens that is out of vocab size. modulo makes it 0
    a, _, _ = m(x)
    b, _, _ = m(y)
    assert torch.allclose(a[:,:12], b[:,:12], atol=1e-5) # atol allow tiny changes
    assert not torch.allclose(a[:, 12:], b[:, 12:], atol=1e-5)

def test_can_overfit_one_batch(cfg):
    '''If I repeatedly show GPT the exact same examples, can it learn them and 
    significantly reduce its prediction error?'''
    torch.manual_seed(42)
    m = GPT(cfg)
    optimizer = torch.optim.AdamW(
        m.parameters(), lr= 1e-3
    )
    x = torch.randint(0, cfg.vocab_size, (4,16))
    y = torch.roll(x,-1, dims=1) # shift the data to one step left. dims =1 makes sure it takes the sequence
    first = m(x,y)[1].item()
    for _ in range(100):
        loss = m(x,y)[1]
        optimizer.zero_grad()  # every times make new grad instead of accumulating
        loss.backward()     # backpropagation
        optimizer.step()    # update the weights
    final = m(x,y)[1].item()
    assert final < 0.3 * first  # is the loss reduced by 70%


def test_weight_tying(cfg):
    m = GPT(cfg)
    assert m.lm_head.weight is m.transformer.wte.weight

def test_attention_capture_matches_sdpa(cfg):
    '''Checking two types of attention math matches each other'''
    m = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2,10))
    ref, _,_ = m(x)
    m.set_attention_capture(True)
    out,_,_ = m(x)
    pats = [b.attn.last_attn for b in m.transformer.h]  # takes the last attn of each block

    assert torch.allclose(ref,out, atol=1e-4)
    assert pats[0].shape == (2, cfg.n_head, 10,10)
    assert torch.allclose(pats[0].sum(-1), torch.ones(2, cfg.n_head, 10), atol=1e-5)
    assert torch.triu(pats[0], diagonal=1).abs().sum() == 0  # no peeking ahead






