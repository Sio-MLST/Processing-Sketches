"""
Reference NumPy forward pass for TinyWord-v2-128k (Qwen3 architecture, 2 layers).
Loads model.safetensors + tokenizer.json with no torch/transformers dependency.

Used to check that a JS port matches, and to sample test words.
"""
import json
import struct
import numpy as np

D = 48          # hidden size
HEAD = 48       # head dim (1 head)
THETA = 1000.0
EPS = 1e-6
LAYERS = 2


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        raw = f.read()
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        s, e = info["data_offsets"]
        arr = np.frombuffer(raw[s:e], dtype="<f4").reshape(info["shape"]).astype(np.float32)
        tensors[name] = arr
    return tensors


def rmsnorm(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w


def rope_cs(T):
    inv = 1.0 / (THETA ** (np.arange(0, HEAD, 2) / HEAD))
    freqs = np.outer(np.arange(T), inv)            # (T, HEAD/2)
    emb = np.concatenate([freqs, freqs], -1)       # (T, HEAD)
    return np.cos(emb), np.sin(emb)


def rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], -1)


def forward(W, ids):
    """ids: list of token ids. Returns logits for the last position (V,)."""
    T = len(ids)
    x = W["model.embed_tokens.weight"][ids]        # (T, D)
    cos, sin = rope_cs(T)
    mask = np.triu(np.full((T, T), -np.inf, np.float32), 1)
    for l in range(LAYERS):
        p = f"model.layers.{l}."
        h = rmsnorm(x, W[p + "input_layernorm.weight"])
        q = h @ W[p + "self_attn.q_proj.weight"].T
        k = h @ W[p + "self_attn.k_proj.weight"].T
        v = h @ W[p + "self_attn.v_proj.weight"].T
        q = rmsnorm(q, W[p + "self_attn.q_norm.weight"])
        k = rmsnorm(k, W[p + "self_attn.k_norm.weight"])
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        att = (q @ k.T) / np.sqrt(HEAD) + mask
        att = np.exp(att - att.max(-1, keepdims=True))
        att = att / att.sum(-1, keepdims=True)
        o = (att @ v) @ W[p + "self_attn.o_proj.weight"].T
        x = x + o
        h2 = rmsnorm(x, W[p + "post_attention_layernorm.weight"])
        g = h2 @ W[p + "mlp.gate_proj.weight"].T
        u = h2 @ W[p + "mlp.up_proj.weight"].T
        act = g / (1 + np.exp(-g)) * u             # silu(g) * u
        x = x + act @ W[p + "mlp.down_proj.weight"].T
    x = rmsnorm(x, W["model.norm.weight"])
    logits = x[-1] @ W["model.embed_tokens.weight"].T   # tied output head
    return logits


# ----- tokenizer (byte-level BPE from tokenizer.json) -----
class Tok:
    def __init__(self, path):
        j = json.load(open(path, encoding="utf-8"))
        self.vocab = j["model"]["vocab"]
        self.inv = {v: k for k, v in self.vocab.items()}
        self.ranks = {tuple(m): i for i, m in enumerate(j["model"]["merges"])}
        self.bos = self.vocab["<s>"]
        self.eos = self.vocab["</s>"]

    def encode_word(self, w):
        """Encode a plain lowercase word (no spaces)."""
        parts = list(w)
        while True:
            best, bi = None, None
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if bi is None:
                break
            parts = parts[:bi] + [parts[bi] + parts[bi + 1]] + parts[bi + 2:]
        return [self.vocab[p] for p in parts]

    def text(self, tid):
        return self.inv[tid].replace("Ġ", " ")


def sample(W, tok, n=10, max_new=12, temp=1.0, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        ids = [tok.bos]
        s = ""
        for _ in range(max_new):
            lg = forward(W, ids) / temp
            lg[len(tok.vocab):] = -np.inf      # ids beyond the tokenizer vocab have no text
            p = np.exp(lg - lg.max())
            p /= p.sum()
            nxt = int(rng.choice(len(p), p=p))
            if nxt == tok.eos:
                break
            ids.append(nxt)
            s += tok.text(nxt)
        out.append(s)
    return out


if __name__ == "__main__":
    here = "/root/.claude/uploads/19019212-b595-5c9f-90e1-28648b114ab6/"
    W = load_safetensors(here + "bbe914c5-model.safetensors")
    tok = Tok(here + "88b290f4-tokenizer.json")
    print("vocab", len(tok.vocab), "bos", tok.bos, "eos", tok.eos)
    print("samples:", sample(W, tok, n=12))
