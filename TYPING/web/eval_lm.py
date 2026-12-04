"""
Measure T9 suggestion quality: for common English words, type their digit code and check
where the true word ranks among the model's candidates.

Compares:
  - mlp:      the 159 KB character MLP (lm.json)
  - tinyword: TinyWord-v2-128k token model, beam search constrained to the typed digits
"""
import json
import numpy as np
from wordfreq import top_n_list
import tinyword_ref as tw

KEY = {}
for d, g in {2: "abc", 3: "def", 4: "ghi", 5: "jkl", 6: "mno", 7: "pqrs", 8: "tuv", 9: "wxyz"}.items():
    for c in g:
        KEY[c] = str(d)

def code(w):
    return "".join(KEY[c] for c in w)

# ---------- MLP candidates (python port of lm.js) ----------
M = json.load(open("lm.json"))
E = np.array(M["E"]).reshape(M["V"], M["EMB"])
W1 = np.array(M["W1"]).reshape(M["K"] * M["EMB"], M["HID"])
b1 = np.array(M["b1"])
W2 = np.array(M["W2"]).reshape(M["HID"], M["V"])
b2 = np.array(M["b2"])
ALPHA = "abcdefghijklmnopqrstuvwxyz"

def mlp_probs(ctx):
    x = E[ctx].reshape(-1)
    h = np.tanh(x @ W1 + b1)
    z = h @ W2 + b2
    p = np.exp(z - z.max())
    return p / p.sum()

def mlp_candidates(digits, beam=40, out=12):
    L = len(digits)
    beams = [("", 0.0)]
    fin = []
    for step in range(L + 7):
        nxt = []
        for s, lp in beams:
            ids = [M["BOS"]] * M["K"] + [ALPHA.index(c) for c in s]
            p = mlp_probs(ids[-M["K"]:])
            if step >= L and step > 0:
                fin.append((s, lp + np.log(p[M["END"]] + 1e-12)))
            if step == L + 6:
                continue
            allowed = group(digits[step]) if step < L else ALPHA
            for ch in allowed:
                nxt.append((s + ch, lp + np.log(p[ALPHA.index(ch)] + 1e-12)))
        nxt.sort(key=lambda t: -t[1])
        beams = nxt[:beam]
    fin.sort(key=lambda t: -t[1])
    return [w for w, _ in fin[:out]]

GROUPS = {"2": "abc", "3": "def", "4": "ghi", "5": "jkl", "6": "mno", "7": "pqrs", "8": "tuv", "9": "wxyz"}
def group(d):
    return GROUPS[d]

# ---------- TinyWord constrained beam ----------
WTW = tw.load_safetensors("/root/.claude/uploads/19019212-b595-5c9f-90e1-28648b114ab6/bbe914c5-model.safetensors")
TOK = tw.Tok("/root/.claude/uploads/19019212-b595-5c9f-90e1-28648b114ab6/88b290f4-tokenizer.json")
NV = len(TOK.vocab)
# token text (letters only, lowercase, non-empty) -> digit string
TOKDIG = {}
for t, tid in TOK.vocab.items():
    s = t.replace("Ġ", "")
    if s and all(c in KEY for c in s):
        TOKDIG[tid] = "".join(KEY[c] for c in s)
        TOKTXT = None

def tw_candidates(digits, beam=30, out=12, max_tokens=8):
    L = len(digits)
    # beam item: (token ids, typed-digits consumed, logprob, word text)
    beams = [([TOK.bos], 0, 0.0, "")]
    fin = []
    for step in range(max_tokens):
        nxt = []
        for ids, pos, lp, text in beams:
            lg = tw.forward(WTW, ids)
            lg = lg[:NV].astype(np.float64)
            lp_all = lg - (lg.max() + np.log(np.exp(lg - lg.max()).sum()))
            if pos == L and text:
                fin.append((text, lp + lp_all[TOK.eos]))
            for tid, dig in TOKDIG.items():
                if pos + len(dig) > L:
                    continue
                if "".join(digits[pos:pos + len(dig)]) != dig:
                    continue
                nxt.append((ids + [tid], pos + len(dig), lp + lp_all[tid], text + TOK.text(tid)))
        nxt.sort(key=lambda t: -t[2])
        beams = nxt[:beam]
        if not beams:
            break
    fin.sort(key=lambda t: -t[1])
    seen, res = set(), []
    for w, _ in fin:
        if w not in seen:
            seen.add(w)
            res.append(w)
        if len(res) >= out:
            break
    return res

# ---------- evaluation ----------
if __name__ == "__main__":
    import sys
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    pool = [w for w in top_n_list("en", 3000) if w.isalpha() and w.isascii() and w.islower() and 3 <= len(w) <= 8]
    rng = np.random.default_rng(1)
    test = list(rng.choice(pool, size=N, replace=False))
    res = {"mlp": [], "tinyword": []}
    for w in test:
        d = code(w)
        for name, fn in [("mlp", mlp_candidates), ("tinyword", tw_candidates)]:
            cands = fn([c for c in d])
            res[name].append(cands.index(w) + 1 if w in cands else 99)
    for name, ranks in res.items():
        r = np.array(ranks)
        print(f"{name:10s} top1 {np.mean(r == 1):.2f}  top3 {np.mean(r <= 3):.2f}  top12 {np.mean(r <= 12):.2f}  (n={N})")
