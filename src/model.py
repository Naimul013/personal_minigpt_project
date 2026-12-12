import math
import inspect
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import GPTConfig

KV = tuple[torch.Tensor, torch.Tensor]  # (k, v), each (B, n_head, T, head_dim)

#--------------------------------------------------------------------------------layer norm
class LayerNorm(nn.Module):
    ''' LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False '''
    def __init__(self, n_dim: int, bias: bool , eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_dim)) # learnable param
        self.bias = nn.Parameter(torch.zeros(n_dim)) if bias else None
        self.eps = eps  # avoid division by zero
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, self.eps)

class RMSNorm(nn.Module):
    '''Root mean square layer norm'''
    def __init__(self, n_dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = n_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(n_dim)) # learnable param
    def forward(self, x:torch.Tensor)-> torch.Tensor:
        x_type = x.float()
        rmsnorm = x_type * torch.rsqrt(x_type.pow(2).mean(-1, keepdim = True) + self.eps)  
        return self.weight * rmsnorm.type_as(x)

def makenorm(cfg: GPTConfig) -> nn.Module:
    return RMSNorm(cfg.n_embd) if cfg.norm == 'rmsnorm' else LayerNorm(cfg.n_embd, bias = cfg.bias)

#---------------------------------------------------------------------------------RoPE 

def rope_cache(head_dim: int, max_len: int, base: float)-> tuple[torch.Tensor, torch.Tensor]:
    '''Computing sine and cosine that will be stored as cache for RoPE'''
    assert head_dim % 2 == 0, 'Rope needs even head_dim'
    inv_freq = 1.0 / (
        base ** 
        ((torch.arange(0, head_dim, 2).float()) / head_dim) # take the pair (head_dim/2)
        )
    freq = torch.outer(torch.arange(max_len).float(), inv_freq)  # position emb * inv_freq (max_len,head_dim/2)
    return freq.cos(), freq.sin()

def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor)-> torch.Tensor:
    '''Apply RoPE to tensor x'''
    half = x.shape[-1]//2
    x1,y1 = x[..., :half].float(), x[..., half:].float()
    x_rope = torch.cat([x1 * cos - y1 * sin, x1 * sin + y1 * cos], dim = -1)
    return x_rope.type_as(x)

#---------------------------------------------------------------------------------Self attention

class SelfAttention(nn.Module):
    def __init__(self, cfg:GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, 'n_embd must be divisible by n_head'
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.n_dim = cfg.n_embd // cfg.n_head
        self.c_attn = nn.Linear(cfg.n_embd, 3* cfg.n_embd, bias = cfg.bias) # building qkv together
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias = cfg.bias)
        self.attn_droput = cfg.dropout   # It just stores the dropout value, it is not a layer. The actual dropout layer is defined below.
        self.residual_dropout = nn.Dropout(cfg.dropout)  # This is where dropout is applied to the output of the attention layer.
        self.capture = False # This is a flag/hookup to indicate whether to capture the attention weights for visualization or not.
        self.last_attn : torch.Tensor | None = None # This will store the last attention weights if capture is True.

    def forward(self, x: torch.Tensor, rope : tuple[torch.Tensor, torch.Tensor] | None, past_kv: KV | None= None)-> tuple[torch.Tensor, KV]:
        B, T, C = x.size()
        qkv = self.c_attn(x) # (B, T, 3 * C)
        q,k,v = qkv.split(C, dim = 2) # (B, T, C)
        q = q.view(B, T, self.n_head, self.n_dim).transpose(1, 2) # (B, n_head, T, n_dim)
        k = k.view(B, T, self.n_head, self.n_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.n_dim).transpose(1, 2)

        start = 0 if past_kv is None else past_kv[0].size(2) # takes the T of past_kv
        if rope is not None:
            cos, sin = rope[0][start : start + T], rope[1][start : start + T]
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim = 2)
            v = torch.cat([past_kv[1], v], dim = 2)

        present: KV = (k, v)
        S = k.size(2) # sequence length of past_kv + current_k

        if self.capture:
            att = (q @ k.transpose(-2,-1)) / math.sqrt(self.n_dim)
            mask = torch.ones(T, S, dtype = torch.bool, device = x.device).tril(diagonal = S - T)
            att = att.masked_fill(~mask, float('-inf')).softmax(dim=-1)
            self.last_attn = att.detach() # detach the last attention weights to avoid backprop through them and save memory draft
            y = att @ v

        else:
            dropout = self.attn_droput if self.training else 0.0
            if past_kv is None:
                y = F.scaled_dot_product_attention(q, k, v, dropout_p = dropout, is_causal = True)
            elif T == 1:
                y = F.scaled_dot_product_attention(q, k, v, dropout_p = dropout) # no need for casual mask since T = 1
            else: # multiple sequence
                mask = torch.ones(T, S, dtype= bool, device= x.device).tril(diagonal= S - T)
                y = F.scaled_dot_product_attention(q, k, v, mask, dropout)

        y = y.transpose(1,2).contiguous().view(B, T, C)
        return self.residual_dropout(self.c_proj(y)), present

class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4*cfg.n_embd, bias=cfg.bias)
        self.c_proj = nn.Linear(4* cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x), approximate='tanh'))) # nn.linear does matmul under the hood 

class SwiGLU(nn.Module):
    '''Modern version of MLP'''
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        hidden = 64 * ((int(8 * cfg.n_embd / 3) + 63) // 64)
        self.c_gate = nn.Linear(cfg.n_embd, hidden, bias= cfg.bias)
        self.c_fc = nn.Linear(cfg.n_embd, hidden, bias= cfg.bias)
        self.c_proj = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)
    def forward(self, x: torch.Tensor):
        return self.dropout(self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln_1 = makenorm(cfg)
        self.attn = SelfAttention(cfg)
        self.ln_2 = makenorm(cfg)
        self.mlp = SwiGLU(cfg) if cfg.mlp == 'swiglu' else MLP(cfg)
    

    def forward(self, x: torch.Tensor, rope = None, past_kv = None):
        attention , present = self.attn(self.ln_1(x), rope, past_kv)
        x = attention + x
        x = x + self.mlp(self.ln_2(x))
        return x, present

#--------------------------------------------------------------------------------GPT
class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        mods = {
            'wte': nn.Embedding(cfg.vocab_size, cfg.n_embd), # token embedding ()
            'dropout': nn.Dropout(cfg.dropout),
            'h': nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
            'ln_f': makenorm(cfg)
        }

        if cfg.pos_emb == 'learned':
            mods['wpe'] = nn.Embedding(cfg.block_size, cfg.n_embd) # positional embedding
        self.transformer = nn.ModuleDict(mods)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias= False) # vocab prediction head
        if cfg.tie_weights:
            self.lm_head.weight  = self.transformer.wte.weight # tieing weight between them to reduce trainable params as their weight is same

        if cfg.pos_emb == 'rope':
            assert cfg.n_embd % cfg.n_head == 0, 'n_embd must be divisible by n_head'
            cos, sin = rope_cache(cfg.n_embd / cfg.n_head, max_len= cfg.block_size, base = cfg.rope_theta)
            self.register_buffer('rope_cos', cos, persistent=False)
            self.register_buffer('rope_sin', sin, persistent=False) # Lets model use pre calcualted sin , cos value without calculating each time inside model

        self.apply(self._init_weights)
        # scaling residual-branch output projection small since they can accumulate a lot when network keeps adding layer
        for name, params in self.named_parameters():
            if name.endswith('c_proj.weights'):
                nn.init.normal(
                    params,
                    mean= 0.0,
                    std= 0.02/ math.sqrt(2*cfg.n_layer)
                )

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal(m.weight, mean = 0.0, std = 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

        elif isinstance(m, nn.Embedding):
            nn.init.normal(m.weight, mean = 0.0, std = 0.02)

    def num_params(self, non_embedding: bool = True) -> int:
        n = sum(p.numel() for p in self.parameters()) # numel return params number like (768, 768 ) = 768*768
        if non_embedding and 'wpe' in self.transformer:
            n -= self.transformer.wpe.weight.numel()
        return n

    def forward(
        self,
        idx: torch.Tensor, # input tokens
        targets: torch.Tensor | None = None, # receives input token then tries to predict
        past_kvs: list[KV] | None = None,
        use_cache: bool = False,
        last_only: bool = False,  # logit for the last id if true else logit for all the id

    )-> tuple[torch.Tensor, torch.Tensor | None, list[KV] | None]: # model logit, training loss, updated kv

        B,T = idx.size()
        start = 0 if past_kvs is None else past_kvs[0][0].size()
        assert start + T <= self.cfg.block_size, (
            f"sequence of {start + T} exceeds block_size {self.cfg.block_size}"
        )

        x = self.transformer.wte(idx)
        if self.cfg.pos_emb == 'learned':
            x = x + self.transformer.wpe(torch.arange(start, start + T, device=idx.device))
        x = self.transformer.dropout(x)
        rope = (self.rope_cos, self.rope_sin) if self.cfg.pos_emb == 'rope' else None
        presents: list[KV] | None = [] if use_cache else None
        for i , block in enumerate(self.transformer.h):
            x, present = block(x, rope, None if past_kvs is None else past_kvs[i])
            if presents is not None:
                presents.append(present)
        


        x = self.transformer.ln_f(x)
        if last_only:
            x = x[:, [-1], :]
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), # logits.view(-1) flatten the multi dimension into one dimension vector. here b,t got flattened together. logits.size(-1) is dic
                targets.view(-1), # flatten B,T. targets don't have dic
                ignore_index= -1, # sometime target data can contains -1. 
            )
        return logits, loss, presents

    def set_attention_capture(self, on: bool)-> None:
        for block in self.transformer.h:
            block.attn.capture = on
            if not on:
                block.attn.last_attn = None

    def configure_optimizer(self, weight_decay, lr, betas, devise_type):
        params = [p for p in self.parameters() if p.requires_grad] # Takes only the parameters that need gradient
        decay = [p for p in params if p.dim() >= 2]  # Takes the matrix like params (avoiding layernorm, biases that has shape(1,))
        no_decay = [p for p in params if p.dim() < 2]  # biases + norm gains
        groups = [
            {'params': decay, 'weight_decay': weight_decay},
            {'params': no_decay, 'weight_decay': 0.0},
        ]
        fused_ok = 'fused' in inspect.signature(torch.optim.AdamW).parameters # checking if fused adamw supported
        return torch.optim.AdamW(
            groups,
            lr=lr,
            betas=betas,
            fused = True if (fused_ok and devise_type == 'Cuda') else None
        )


    