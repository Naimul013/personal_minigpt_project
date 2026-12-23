import pytest#

from tokenizer import BPETokenizer

TEXT = ("the quick brown fox jumps over the lazy dog. " * 40
        + "Hello, world! It's 2026 and naïve café ☕ tokens matter. " * 30)

@pytest.fixture(scope='module') # fixture is important because instead of training tokenizer each time for testing each part. we tell pytest that this is fixture and other test can use its return
def tok():
    t = BPETokenizer()
    t.train(text= TEXT, vocab_size= 300)
    return t

    

def test_roundtrip(tok):
    '''checks whether encoding and decoding preserve text or not'''
    for s in ["hello world", "naïve café ☕", "  leading and trailing  ", "", "It's 2026!"]:
        assert tok.decode(tok.encode(s)) == s

def test_training_compresses(tok):
    '''checks whether tokenizer could merge most frequent pair together to reduce size of the TEXT when encoding'''
    raw = len(TEXT.encode('utf-8'))
    assert len(tok.encode(TEXT)) < 0.6 * raw

def test_special_token(tok):
    ids = tok.encode("a<|endoftext|>b")
    assert tok.eot_id in ids
    assert tok.decode(ids) == "a<|endoftext|>b"
    assert tok.eot_id not in tok.encode("a<|endoftext|>b", allow_special=False)

def test_vocab_size(tok):
    assert tok.vocab_size == 300

def test_save_load(tok, tmp_path):
    tok.save(tmp_path /'temp.json')
    t2 = BPETokenizer.load(tmp_path / 'temp.json')
    assert t2.encode(TEXT[:500]) == tok.encode(TEXT[:500])


