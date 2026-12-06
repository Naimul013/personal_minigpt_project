
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class GPTConfig:
    vocab_size: int = 4096 # 50257 in official
    block_size: int = 256  # 1024 in official gpt # this is context window
    n_layer: int = 6       # 12
    n_head: int = 6
    n_embd: int = 384      # 768 in official
    dropout: float = 0.0
    bias: bool = True
    # ---- architecture switch -----
    pos_emb: str = 'learned'    # mathematical label # "learned" (GPT-2) | "rope"
    norm: str = 'layernorm'     # "layernorm" (GPT-2) | "rmsnorm
    mlp: str = 'gelu'
    rope_theta: float = 10000.0
    tie_weights: bool = True

    def __post__init__(self):
        assert self.pos_emb in {"learned", "rope"}, f"bad pos_emb {self.pos_emb}"
        assert self.norm in {"layernorm", "rmsnorm"}, f"bad norm {self.norm}"
        assert self.mlp in {"gelu", "swiglu"}, f"bad mlp {self.mlp}"
        assert self.n_embd % self.n_head == 0, "n_embd must be divisible by n_head"
        if self.pos_emb == "rope":
            assert (self.n_embd // self.n_head) % 2 == 0, "RoPE needs an even head_dim"


@dataclass
class TrainConfig:
    # dir paths
    run_name: str = 'run'
    out_dir: str = 'runs'
    data_dir: str = 'data/stories'
    # batching and training length
    batch_size: int = 64
    grad_accum: int = 2     # instead of updating weights after 64 batch, it creates 128 macro batch and then update
    max_steps: int = 5000   # training will stop after 5000 times weight update
    # learning rate
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 200  # Instead of starting lr from a high value it will reach 1e-3 after 200 steps (linearly)
    weight_decay: float = 0.1   # L2 regularisation to keep weights to growing
    beta1: float = 0.9          # adam optimiser
    beta2: float = 0.95
    grad_clip: float = 1.0      # If a batch produces massive gradient spike, it keeps them under 1
    # evaluation, logging and checkpoint
    eval_interval: int = 250    # Pause training every 250 steps to measure validation loss on unseen data.
    eval_iters: int = 50        # Average validation loss across 50 validation batches so the number isn't noisy.
    log_interval: int = 10      # it will print log info in every 10 steps, so it is seen running
    ckpt_interval: int = 500    # Save a .pt checkpoint (model weights, optimizer state, step count, and config) every 500 steps.
    # gpu 
    dtype: str = 'float16'
    compile: bool = False
    seed: int = 1337
    resume: bool = False
    time_limit_hours: float = 0.0  # >0: save + exit cleanly (Kaggle sessions die at 12h)
    wandb: bool = False
    wandb_project: str = "minigpt-project"

def _deep_merge(base: dict, new: dict)-> dict:
    '''Merge new value for a dict key inside existing dict and not overriding existing dictionary'''
    out = dict(base)
    for key, value in new.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key],value)
        else:
            out[key] = value
    return out

def load_yaml(path: str | Path) -> dict[str, Any]:
        path = Path(path)
        cfg = yaml.safe_load(path.read_text()) or {}
        # if any config is connected to another config 'default.yaml'. It removes that and stores inside base
        base = cfg.pop('__base__', None)
        if base:
            cfg = _deep_merge(load_yaml(path.parent / base), cfg)
        return cfg

def _coerce(raw: str, type_name: str)-> Any:
        if type_name == 'bool':
            return raw.lower() in {"1", "true", "yes", "y"}     # return true if raw.lower is in {}
        return {'int': int, 'float': float, 'str': str}[type_name](raw)     # dictionary lookup. It becomes int(raw)

def build_config(path: str | Path | None = None, overrides: list[str] | tuple[str, ...] = ()
)-> tuple[GPTConfig, TrainConfig]:

    """Load YAML (`model:` / `train:` sections), then apply `key=value` overrides.

    Overrides may be prefixed (`model.n_layer=4`, `train.lr=3e-4`) or bare (`lr=3e-4`).
    """
    
    raw = load_yaml(path) if path is not None else {}
    model_raw = raw.get('model', {})
    train_raw = raw.get('train', {})
    model_f = {f.name : f.type for f in fields(GPTConfig)}
    train_f = {f.name : f.type for f in fields(TrainConfig)}
    for ov in overrides:
        key, _, value = ov.partition('=')
        section, _, name = key.rpartition('.')
        if section in ('model', '') and name in model_f and (section == 'model' and name not in train_f):
            model_raw[name] = _coerce(value, model_f[name])
        elif section in ('train', '') and name in train_f:
            train_raw[name] = _coerce(value, train_f[name])
        else:
            raise ValueError(f"Unknown config override: {ov}")
    return GPTConfig(**model_raw), TrainConfig(**train_raw)
            
         


    
