// Browser port of TinyWord-v2-128k (Qwen3, 2 layers, hidden 48) for T9 candidates.
// Matches tinyword_ref.py. Needs tinyword.safetensors and tinyword_tokenizer.json.

const TW_D = 48, TW_HALF = 24, TW_LAYERS = 2, TW_EPS = 1e-6, TW_THETA = 1000, TW_VOCAB = 1200;
const T9_KEY = { a:"2",b:"2",c:"2",d:"3",e:"3",f:"3",g:"4",h:"4",i:"4",j:"5",k:"5",l:"5",
                 m:"6",n:"6",o:"6",p:"7",q:"7",r:"7",s:"7",t:"8",u:"8",v:"8",w:"9",x:"9",y:"9",z:"9" };

// Parse a .safetensors buffer into { name: {shape, data: Float32Array} }
function twParseSafetensors(buf) {
  const dv = new DataView(buf);
  const n = Number(dv.getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n)));
  const base = 8 + n;
  const W = {};
  for (const k of Object.keys(header)) {
    if (k === "__metadata__") continue;
    const [s, e] = header[k].data_offsets;
    W[k] = { shape: header[k].shape, data: new Float32Array(buf.slice(base + s, base + e)) };
  }
  return W;
}

// Parse tokenizer.json (byte-level BPE vocab). Only letter-only tokens are kept for T9.
function twParseTokenizer(json) {
  const vocab = json.model.vocab;
  const text = {};
  for (const t of Object.keys(vocab)) text[vocab[t]] = t.replace(/Ġ/g, " ");
  const tokdig = [];
  for (const t of Object.keys(vocab)) {
    const s = t.replace(/Ġ/g, "");
    if (s && [...s].every(c => T9_KEY[c])) tokdig.push([vocab[t], [...s].map(c => T9_KEY[c]).join("")]);
  }
  return { bos: vocab["<s>"], eos: vocab["</s>"], text, tokdig };
}

function twMatVec(w, x) {
  const [out, inn] = w.shape;
  const y = new Float64Array(out);
  for (let o = 0; o < out; o++) {
    let s = 0;
    const row = o * inn;
    for (let i = 0; i < inn; i++) s += w.data[row + i] * x[i];
    y[o] = s;
  }
  return y;
}

function twRms(x, w) {
  let ss = 0;
  for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
  const r = 1 / Math.sqrt(ss / x.length + TW_EPS);
  const y = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) y[i] = x[i] * r * w.data[i];
  return y;
}

// Forward pass for a full token sequence. Returns logits over the 1200 real tokens.
function twForward(W, ids) {
  const T = ids.length;
  const E = W["model.embed_tokens.weight"];
  let X = ids.map(id => Float64Array.from(E.data.subarray(id * TW_D, id * TW_D + TW_D)));

  // RoPE tables: emb[i] = emb[i+24] = t * inv[i % 24]
  const inv = new Float64Array(TW_HALF);
  for (let j = 0; j < TW_HALF; j++) inv[j] = 1 / Math.pow(TW_THETA, (2 * j) / TW_D);
  const cos = [], sin = [];
  for (let t = 0; t < T; t++) {
    const c = new Float64Array(TW_D), s = new Float64Array(TW_D);
    for (let i = 0; i < TW_D; i++) {
      const f = t * inv[i % TW_HALF];
      c[i] = Math.cos(f); s[i] = Math.sin(f);
    }
    cos.push(c); sin.push(s);
  }
  const rotHalf = v => {
    const r = new Float64Array(TW_D);
    for (let i = 0; i < TW_HALF; i++) { r[i] = -v[i + TW_HALF]; r[i + TW_HALF] = v[i]; }
    return r;
  };
  const rope = (v, t) => {
    const r = rotHalf(v), y = new Float64Array(TW_D);
    for (let i = 0; i < TW_D; i++) y[i] = v[i] * cos[t][i] + r[i] * sin[t][i];
    return y;
  };

  for (let l = 0; l < TW_LAYERS; l++) {
    const p = `model.layers.${l}.`;
    const H = X.map(x => twRms(x, W[p + "input_layernorm.weight"]));
    let Q = H.map(h => twRms(twMatVec(W[p + "self_attn.q_proj.weight"], h), W[p + "self_attn.q_norm.weight"]));
    let K = H.map(h => twRms(twMatVec(W[p + "self_attn.k_proj.weight"], h), W[p + "self_attn.k_norm.weight"]));
    const V = H.map(h => twMatVec(W[p + "self_attn.v_proj.weight"], h));
    Q = Q.map((q, t) => rope(q, t));
    K = K.map((k, t) => rope(k, t));

    const O = [];
    for (let i = 0; i < T; i++) {
      const sc = [];
      let mx = -Infinity;
      for (let j = 0; j <= i; j++) {
        let d = 0;
        for (let k = 0; k < TW_D; k++) d += Q[i][k] * K[j][k];
        d /= Math.sqrt(TW_D);
        sc.push(d);
        if (d > mx) mx = d;
      }
      let den = 0;
      for (let j = 0; j <= i; j++) { sc[j] = Math.exp(sc[j] - mx); den += sc[j]; }
      const out = new Float64Array(TW_D);
      for (let j = 0; j <= i; j++) {
        const a = sc[j] / den;
        for (let k = 0; k < TW_D; k++) out[k] += a * V[j][k];
      }
      O.push(twMatVec(W[p + "self_attn.o_proj.weight"], out));
    }
    X = X.map((x, t) => x.map((v, k) => v + O[t][k]));

    X = X.map(x => {
      const h2 = twRms(x, W[p + "post_attention_layernorm.weight"]);
      const g = twMatVec(W[p + "mlp.gate_proj.weight"], h2);
      const u = twMatVec(W[p + "mlp.up_proj.weight"], h2);
      const a = new Float64Array(g.length);
      for (let i = 0; i < g.length; i++) a[i] = (g[i] / (1 + Math.exp(-g[i]))) * u[i];
      const dn = twMatVec(W[p + "mlp.down_proj.weight"], a);
      return x.map((v, k) => v + dn[k]);
    });
  }

  const xn = twRms(X[T - 1], W["model.norm.weight"]);
  const logits = new Float64Array(TW_VOCAB);
  for (let c = 0; c < TW_VOCAB; c++) {
    let s = 0;
    for (let k = 0; k < TW_D; k++) s += E.data[c * TW_D + k] * xn[k];
    logits[c] = s;
  }
  return logits;
}

// Beam search over tokens whose letters fit the typed digits, then free continuation to END.
// Returns [{w, lp}] best first. Same scoring as tw_candidates in eval_lm.py.
function twCandidates(W, tok, digits, opts = {}) {
  const beamN = opts.beam || 60, maxTok = opts.maxTok || 8, outN = opts.out || 12;
  const L = digits.length;
  let beams = [{ ids: [tok.bos], pos: 0, lp: 0, text: "" }];
  const fin = [];
  for (let step = 0; step < maxTok && beams.length; step++) {
    const nxt = [];
    for (const b of beams) {
      const lg = twForward(W, b.ids);
      let mx = -Infinity;
      for (let c = 0; c < TW_VOCAB; c++) if (lg[c] > mx) mx = lg[c];
      let s = 0;
      for (let c = 0; c < TW_VOCAB; c++) s += Math.exp(lg[c] - mx);
      const lse = mx + Math.log(s);
      if (b.pos === L && b.text) fin.push({ w: b.text, lp: b.lp + (lg[tok.eos] - lse) });
      for (const [tid, dig] of tok.tokdig) {
        if (b.pos + dig.length > L) continue;
        if (digits.substr(b.pos, dig.length) !== dig) continue;
        nxt.push({ ids: [...b.ids, tid], pos: b.pos + dig.length, lp: b.lp + (lg[tid] - lse), text: b.text + tok.text[tid] });
      }
    }
    nxt.sort((a, b) => b.lp - a.lp);
    beams = nxt.slice(0, beamN);
  }
  fin.sort((a, b) => b.lp - a.lp);
  const seen = new Set(), res = [];
  for (const f of fin) {
    if (seen.has(f.w)) continue;
    seen.add(f.w);
    res.push(f.w);
    if (res.length >= outN) break;
  }
  return res;
}

if (typeof module !== "undefined") module.exports = { twParseSafetensors, twParseTokenizer, twForward, twCandidates };
