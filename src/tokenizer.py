"""Byte-level BPE tokenizer written from scratch (GPT-2 style), plus a tiktoken wrapper.

Training works on *word frequencies* (not the raw byte stream) and updates pair counts
incrementally, so training a 4k vocab on a few MB of text takes seconds-minutes in pure Python.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict # defaultdict gives initial value 0 to missing keys
from pathlib import Path

import regex as re
import tiktoken

# GPT-2's pre-tokenisation pattern: contractions, letters, digits, punctuation, whitespace.
GPT2_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
EOT = "<|endoftext|>"

def merge_ids(ids: list[int], pair: tuple[int,int], new_id: int)-> list[int]:
    '''merge pair with a new id. pair is determined by bpe tokenizer'''
    output, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
            output.append(new_id)
            i += 2
        else:
            output.append(ids[i]) 
            i += 1
    return output

class BPETokenizer:
    def __init__(self, merges: list[tuple[int,int]] | None = None, pattern = GPT2_PATTERN):
        self.pattern = pattern
        self._re = re.compile(pattern)
        self.merges: dict[tuple[int,int], int] = {}
        self.special: dict[str, int] = {}
        self._cache: dict[str, list[int]] = {}
        self._set_merges(merges or [])

    #---construction---------------------------------------------------
    def _set_merges(self, merge_list: list[tuple[int,int]])-> None:
        self.merges = {tuple(p): 256 + i for i,p in enumerate(merge_list)}
        self.special = {EOT: 256 + len(self.merges)}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256) }
        for (a,b), idx in self.merges.items():
            self.vocab[idx] = self.vocab[a] + self.vocab[b]
        self._cache.clear()


    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special)

    @property
    def eot_id(self)-> int:
        return self.special[EOT]

    def train(self, text: str, vocab_size: int, verbose: bool = False)->None:
        n_merges = vocab_size - 256 -1  # 1 id for eot
        assert n_merges > 0 , 'vocab_size must be 257'
        counts = Counter(m.group(0) for m in self._re.finditer(text)) # return a dic with word and their frequency {'hello': 3}
        words = [list(w.encode('utf-8')) for w in counts]   # convert the texts into a list of encoded int [[10,20,30,40,50]]
        freqs = list(counts.values())   # stores the freqs of word [3]

        pair_counts: dict[tuple[int,int], int] = defaultdict(int)    # (20,30) : 3
        where: dict[tuple[int,int], set[int]] = defaultdict(set)    # (20,30) : {0,1,2}
        for wi, w in enumerate(words):
            for pair in zip(w,w[1:]):
                pair_counts[pair] += freqs[wi]
                where[pair].add(wi)


        

        merge_list: list[tuple[int,int]] = []
        for i in range(n_merges):
            if not pair_counts:
                break
            best = max(pair_counts, key=lambda x: (pair_counts[x], x)) # take the maximum pair count, if tie, take the count based on x
            new_id = 256 + i
            merge_list.append(best)
            for wi in list(where[best]):    # find the index of the best pair
                w, f = words[wi], freqs[wi] # get the word of the pair and freq
                for pair in zip(w, w[1:]):
                    pair_counts[pair] -= f  # minus frequency
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]   # del because after merge old words become a different word with different id
                w = merge_ids(w, best, new_id)  # merge
                words[wi] = w   # replace the old word with the merged word
                for pair in zip(w, w[1:]):  # add new word's adjacent pairs
                    pair_counts[pair] += f  
                    where[pair].add(wi)
            where.pop(best,None)    # pop best pair
            pair_counts.pop(best, None)
            if verbose and (i + 1) % 200 == 0:  # print progress
                print(f"  merge {i + 1}/{n_merges}: {best} -> {new_id}")
        self._set_merges(merge_list)

    #-- encode/decode-----------------------------------------------------------
    def _encode_chunk(self, chunk: str)-> list[int]:
        '''This uses the self.merges given by the training to merge and output merged ids'''
        hit = self._cache.get(chunk)
        if hit is not None:
            return hit
        ids = list(chunk.encode('utf-8'))
        while len(ids) >= 2:
            pairs = set(zip(ids, ids[1:]))
            pair = min(pairs, key=lambda x: self.merges.get(x, float('inf')))
            if pair not in self.merges:
                break
            ids = merge_ids(ids, pair, self.merges[pair])
        self._cache[chunk] = ids
        return ids

    def encode_ordinary(self, text: str)-> list[int]:
        '''implement the _encode_chunk method'''
        out: list[int] = []
        for m in self._re.finditer(text):
            out.extend(self._encode_chunk(m.group(0)))
        return out

    def encode(self, text: str, allow_special: bool = True)-> list[int]:
        '''this method takes special eot and encode'''
        if not allow_special:
            return self.encode_ordinary(text)
        out : list[int] = []
        parts = re.split("(" + '|'.join(re.escape(s) for s in self.special) + ")", text)    # .escape make sure that text are not interpreted as regex operators
        for part in parts:
            if part in self.special:
                out.append(self.special[part])
            elif part:
                out.extend(self.encode_ordinary(part))
        return out

    def decode(self, ids: list[int])-> str:
        '''decode ids to string'''
        inv_special = {v: k for k, v in self.special.items()}
        chunks: list[bytes] = []
        for i in ids:
            if i in inv_special:
                chunks.append(inv_special[i].encode('utf-8'))   # 'eot' to b'eot'
            else:
                chunks.append(self.vocab[i])
        return b''.join(chunks).decode('utf-8', errors='replace')

    def token_str(self, i: int)-> str:
        '''For visualization'''
        if i in self.special.values():
            return EOT
        return self.vocab[i].decode('utf-8', errors= 'replace')

    # ----save / load-----------------
    def save(self, path: str | Path)-> None:
        blob = {'type': 'bpe', 'pattern': self.pattern, 'merges': [list(pair) for pair in self.merges]}
        Path(path).write_text(json.dumps(blob))

    @classmethod
    def load(cls, path: str | Path)-> BPETokenizer:
        blob = json.loads(Path(path).read_text())
        return cls([tuple(pair) for pair in blob['merges']], blob['pattern'])
    

class TiktokenWrapper:
    def __init__(self, name: str = 'gpt-2'):
        self.enc = tiktoken.get_encoding(name)
        self.vocab_size = self.enc.n_vocab
        self.eot_id = self.enc.eot_token

    def encode(self, text: str, allow_special: bool = True)-> list[int]:
        return self.enc.encode(text, allowed_special= 'all' if allow_special else set())

    def encode_ordinary(self, text: str)-> list[int]:
        return self.encode(text=text, allow_special= False)

    def decode(self, ids: list[int])-> str:
        return self.enc.decode(ids, errors= 'replace')
    def token_str(self, i: int)-> str:
        return self.enc.decode([i])

def get_tokenizer(spec: str | Path):
    if str(spec) == 'gpt-2':
        return TiktokenWrapper('gpt-2')
    return BPETokenizer.load(spec)

                    







