"""
Tiny character-level neural LM for T9 word suggestions.

Data: English word frequencies from the `wordfreq` package (pip install wordfreq).
Model: fixed-window MLP. Previous K characters -> embedding -> tanh hidden -> softmax over
next character (a-z plus END). Trained with Adam in plain NumPy.
Output: lm.json with weights, read by index.html.

Run:  python3 train_lm.py
"""
import json
import numpy as np
from wordfreq import top_n_list, zipf_frequency

rng = np.random.default_rng(0)

K = 3            # context length (previous chars)
EMB = 4          # embedding size per char
HID = 24         # hidden units
N_WORDS = 30000  # vocabulary size taken from frequency list
EPOCHS = 12
BATCH = 256
LR = 0.01

ALPHA = "abcdefghijklmnopqrstuvwxyz"
END = 26          # index of END token
BOS = 26          # used as padding for context (same id; positions distinguish)
V = 27

# ----- data -----
words = [w for w in top_n_list("en", N_WORDS) if w.isalpha() and w.isascii() and w.islower()]
words = list(dict.fromkeys(words))
freqs = np.array([zipf_frequency(w, "en") for w in words])
weights = 10 ** (freqs - freqs.max())          # sampling weight: frequent words dominate
weights = weights / weights.sum()

def encode(w):
    return [ALPHA.index(c) for c in w] + [END]

# Build (context, next) pairs, weighted by word frequency.
X, Y, W = [], [], []
for w, wt in zip(words, weights):
    seq = [BOS] * K + encode(w)
    for i in range(K, len(seq)):
        X.append(seq[i - K:i])
        Y.append(seq[i])
        W.append(wt)
X = np.array(X, dtype=np.int64)
Y = np.array(Y, dtype=np.int64)
W = np.array(W, dtype=np.float64)
W = W / W.mean()   # keep loss scale sane
print(f"{len(words)} words, {len(X)} training pairs")

# ----- params -----
def init(shape, scale):
    return rng.normal(0, scale, shape).astype(np.float32)

P = {
    "E":  init((V, EMB), 0.1),
    "W1": init((K * EMB, HID), 1 / np.sqrt(K * EMB)),
    "b1": np.zeros(HID, np.float32),
    "W2": init((HID, V), 1 / np.sqrt(HID)),
    "b2": np.zeros(V, np.float32),
}
M = {k: np.zeros_like(v) for k, v in P.items()}
S = {k: np.zeros_like(v) for k, v in P.items()}

def forward(ctx):
    e = P["E"][ctx].reshape(len(ctx), K * EMB)          # (B, K*EMB)
    h = np.tanh(e @ P["W1"] + P["b1"])                  # (B, HID)
    logits = h @ P["W2"] + P["b2"]                      # (B, V)
    return e, h, logits

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)

def step(t, ctx, y, w):
    e, h, logits = forward(ctx)
    p = softmax(logits)
    B = len(y)
    loss = -np.log(p[np.arange(B), y] + 1e-9)
    dlog = p.copy()
    dlog[np.arange(B), y] -= 1
    dlog *= w[:, None] / B
    G = {}
    G["W2"] = h.T @ dlog
    G["b2"] = dlog.sum(0)
    dh = (dlog @ P["W2"].T) * (1 - h * h)
    G["W1"] = e.T @ dh
    G["b1"] = dh.sum(0)
    de = (dh @ P["W1"].T).reshape(B, K, EMB)
    dE = np.zeros_like(P["E"])
    np.add.at(dE, ctx, de)
    G["E"] = dE
    # Adam
    b1, b2, eps = 0.9, 0.999, 1e-8
    for k in P:
        M[k] = b1 * M[k] + (1 - b1) * G[k]
        S[k] = b2 * S[k] + (1 - b2) * G[k] ** 2
        mh = M[k] / (1 - b1 ** t)
        sh = S[k] / (1 - b2 ** t)
        P[k] -= LR * mh / (np.sqrt(sh) + eps)
    return float((loss * w).mean())

# ----- train -----
t = 0
n = len(X)
for epoch in range(EPOCHS):
    order = rng.permutation(n)
    total, count = 0.0, 0
    for i in range(0, n, BATCH):
        idx = order[i:i + BATCH]
        t += 1
        total += step(t, X[idx], Y[idx], W[idx]) * len(idx)
        count += len(idx)
    print(f"epoch {epoch + 1}: loss {total / count:.3f}")

# ----- quick check: greedy completions -----
def next_probs(prefix):
    seq = [BOS] * K + [ALPHA.index(c) for c in prefix]
    _, _, logits = forward(np.array([seq[-K:]]))
    return softmax(logits)[0]

for pre in ["th", "qu", "ing", "ze"]:
    p = next_probs(pre)
    top = np.argsort(-p)[:5]
    print(pre, "->", [(ALPHA[i] if i < 26 else "END", round(float(p[i]), 2)) for i in top])

# ----- export -----
SCALE = 50  # int8-style quantization: weight = int / SCALE, decoded in index.html
def r(a):
    return np.round(a * SCALE).astype(int).ravel().tolist()

out = {
    "K": K, "EMB": EMB, "HID": HID, "V": V, "SCALE": SCALE,
    "alpha": ALPHA, "END": END, "BOS": BOS,
    "E": r(P["E"]), "W1": r(P["W1"]), "b1": r(P["b1"]),
    "W2": r(P["W2"]), "b2": r(P["b2"]),
}
with open("lm.json", "w") as f:
    json.dump(out, f, separators=(",", ":"))
print("wrote lm.json", round(len(json.dumps(out)) / 1024), "KB")
