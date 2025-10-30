# train_bpe_transformer.py
# Requirements: Python 3.8+, torch
# pip install torch

from collections import Counter
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import os


## Getting into transformers
# -----------------------
# 1) BPE training + tokenizer
# -----------------------
def train_bpe(corpus_words, num_merges):
    """
    Train BPE merges from a list of words (corpus_words).
    Returns:
      - merges: ordered list of pairs (tuple) that were merged
      - token_set: list of final tokens (strings)
    """
    # Represent each word as a list of characters + </w>
    vocab = Counter([" ".join(list(w) + ['</w>']) for w in corpus_words])

    merges = []
    for _ in range(num_merges):
        # count pairs
        pairs = Counter()
        for word, freq in vocab.items():
            symbols = word.split()
            for i in range(len(symbols)-1):
                pairs[(symbols[i], symbols[i+1])] += freq
        if not pairs:
            break

        best = max(pairs, key=pairs.get)
        merges.append(best)
        new_token = "".join(best)

        # apply merge safely (token by token)
        new_vocab = Counter()
        for word, freq in vocab.items():
            symbols = word.split()
            new_word = []
            i = 0
            while i < len(symbols):
                if i < len(symbols)-1 and (symbols[i], symbols[i+1]) == best:
                    new_word.append(new_token)
                    i += 2
                else:
                    new_word.append(symbols[i])
                    i += 1
            new_vocab[" ".join(new_word)] += freq
        vocab = new_vocab

    # Finally, extract unique tokens from the vocabulary (split final words)
    token_set = set()
    for entry in vocab.keys():
        for tok in entry.split():
            token_set.add(tok)
    # ensure </w> exists
    token_set.add('</w>')
    # sort tokens for stability
    token_list = sorted(list(token_set))
    return merges, token_list


def apply_bpe_to_word(word, merges):
    """
    Apply the merges (ordered list) to a word (string).
    Returns the list of resulting tokens (strings).
    """
    symbols = list(word) + ['</w>']
    # convert to list form
    symbols = symbols[:]
    # For efficiency, create set of merges for quick check isn't enough because order matters,
    # so we iterate until no merge applicable in any order (respecting merges ordering)
    changed = True
    while True:
        made_merge = False
        # Try each merge in the learnt order; apply first applicable
        for a, b in merges:
            i = 0
            new_symbols = []
            while i < len(symbols):
                if i < len(symbols)-1 and (symbols[i], symbols[i+1]) == (a, b):
                    new_symbols.append(a + b)  # merged token
                    i += 2
                    made_merge = True
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols
        if not made_merge:
            break
    return symbols


class BPETokenizer:
    def __init__(self, merges, token_list):
        self.merges = merges  # list of (a,b) tuples in learned order
        self.token_list = token_list
        # map token -> id
        self.token2id = {tok: i for i, tok in enumerate(token_list)}
        self.id2token = {i: tok for tok, i in self.token2id.items()}

    def encode(self, text):
        # split on whitespace (simple). For production use: normalize, lower, punctuation handling.
        ids = []
        for word in text.strip().split():
            toks = apply_bpe_to_word(word, self.merges)
            for tok in toks:
                if tok in self.token2id:
                    ids.append(self.token2id[tok])
                else:
                    # fallback: char-level unknown handling (shouldn't happen if token_list from corpus)
                    # if unknown, add each char
                    for c in tok:
                        ids.append(self.token2id.get(c, self.token2id.get('</w>', 0)))
        return ids

    def decode(self, ids):
        tokens = [self.id2token[i] for i in ids]
        # Join tokens naively; remove </w> markers and return space-separated words
        words = []
        cur = ""
        for t in tokens:
            if t == '</w>':
                if cur:
                    words.append(cur)
                    cur = ""
            else:
                cur += t
        # if leftover
        if cur:
            words.append(cur)
        return " ".join(words)


# -----------------------
# 2) Minimal Transformer encoder
# -----------------------
class SelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, T, C = x.shape
        qkv = self.qkv(x).chunk(3, dim=-1)
        q, k, v = [t.view(B, T, self.n_heads, self.d_k).transpose(1, 2) for t in qkv]
        scores = (q @ k.transpose(-2, -1)) / (self.d_k ** 0.5)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.0):
        super().__init__()
        self.attn = SelfAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        x = x + self.attn(self.norm1(x), mask=mask)
        x = x + self.ff(self.norm2(x))
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, d_ff=256, n_layers=3, max_len=128, dropout=0.0):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model))
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.out = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        # x: [B, T] token ids
        B, T = x.shape
        x = self.embed(x) + self.pos[:, :T, :]
        for blk in self.blocks:
            x = blk(x)
        logits = self.out(x)  # [B, T, vocab]
        return logits


# -----------------------
# 3) Utilities: batching, pad
# -----------------------
def pad_sequences(seqs, pad_id=0):
    maxlen = max(len(s) for s in seqs)
    res = torch.full((len(seqs), maxlen), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        res[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return res


# -----------------------
# 4) Training function (toy)
# -----------------------
def train_small_model(corpus_words, num_merges=50, epochs=50, lr=1e-3, device='cpu'):
    # 1) train bpe
    merges, token_list = train_bpe(corpus_words, num_merges)
    tokenizer = BPETokenizer(merges, token_list)
    vocab_size = len(token_list)
    print(f"[INFO] BPE learned. Vocab size: {vocab_size}")

    # 2) prepare data (encode corpus words as sequences)
    # For a toy example, we make "sentences" by joining some corpus words
    sentences = [
        "exemplo de corpus para treinamento",
        "outro exemplo de palavra",
        "mais um caso de teste",
        "exemplo escondido de uso"
    ]
    # ensure sentences contain words from corpus_words or their forms
    encoded = [tokenizer.encode(s) for s in sentences]
    pad_id = tokenizer.token2id.get('</w>', 0)
    X = pad_sequences(encoded, pad_id=pad_id).to(device)

    # 3) model
    model = TransformerEncoder(vocab_size=vocab_size, d_model=128, n_heads=4, d_ff=256, n_layers=3, max_len=X.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)

    # 4) training loop (reconstruction objective: predict token at each position)
    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        logits = model(X)  # [B, T, V]
        B, T, V = logits.shape
        loss = criterion(logits.view(B*T, V), X.view(B*T))
        loss.backward()
        optimizer.step()
        if epoch % max(10, epochs//5) == 0 or epoch == 1:
            print(f"Epoch {epoch}/{epochs} loss={loss.item():.4f}")

    # 5) save model and tokenizer artifacts

    # Save model configs along with artifacts at the end of training
    config = {
    "vocab_size": vocab_size,
    "d_model": 128,
    "n_heads": 4,
    "d_ff": 256,
    "n_layers": 3,
    "max_len": int(X.shape[1])
    }
    with open("artifacts/config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    os.makedirs("artifacts", exist_ok=True)
    torch.save(model.state_dict(), "artifacts/transformer_bpe.pt")
    with open("artifacts/bpe_merges.json", "w", encoding="utf-8") as f:
        json.dump(merges, f, ensure_ascii=False, indent=2)
    with open("artifacts/token_list.json", "w", encoding="utf-8") as f:
        json.dump(token_list, f, ensure_ascii=False, indent=2)

    print("[INFO] Training completed. Artifacts saved in ./artifacts")
    return tokenizer, model


# -----------------------
# 5) Load & test utilities
# -----------------------
def load_tokenizer_and_model(device='cpu'):
    with open("artifacts/bpe_merges.json", "r", encoding="utf-8") as f:
        merges = json.load(f)
    # merges were saved as list of lists/tuples, ensure tuples
    merges = [tuple(m) for m in merges]
    with open("artifacts/token_list.json", "r", encoding="utf-8") as f:
        token_list = json.load(f)
    with open("artifacts/config.json", "r", encoding="utf-8") as f:
        config = json.load(f)
    tokenizer = BPETokenizer(merges, token_list)
    model = TransformerEncoder(
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        d_ff=config["d_ff"],
        n_layers=config["n_layers"],
        max_len=config["max_len"]
    ).to(device)
    model.load_state_dict(torch.load("artifacts/transformer_bpe.pt", map_location=device))
    model.eval()
    return tokenizer, model


def infer_text(text, tokenizer, model, device='cpu'):
    ids = tokenizer.encode(text)
    if len(ids) == 0:
        return ""
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(x)  # [1, T, V]
        preds = logits.argmax(dim=-1).squeeze(0).tolist()
    decoded = tokenizer.decode(preds)
    return decoded, ids, preds


# -----------------------
# 6) CLI-like usage
# -----------------------
if __name__ == "__main__":
    # Quickly train a toy model (change to a real corpus for larger training)
    corpus = ["exemplo", "de", "corpus", "para", "treinamento", "outro", "palavra", "teste", "uso", "escondido"]
    tokenizer, model = train_small_model(corpus, num_merges=50, epochs=50, lr=1e-3, device='cpu')

    print("\n[INFO] Testing inference on trained model:")
    # Load and test
    tokenizer2, model2 = load_tokenizer_and_model(device='cpu')
    tests = [
        "exemplo de corpus",
        "palavra teste",
        "uso escondido"
    ]
    for t in tests:
        out, ids, preds = infer_text(t, tokenizer2, model2)
        print("INPUT:", t)
        print("ENCODED IDS:", ids)
        print("PRED TOKENS:", preds)
        print("DECODED:", out)
        print("-" * 30)

    print("Script finished.")
