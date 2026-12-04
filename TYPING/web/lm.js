// Runs the tiny character LM from lm.json (see train_lm.py) and proposes words
// for a sequence of T9 digits via beam search.

const ALPHA_LM = "abcdefghijklmnopqrstuvwxyz";
const T9_GROUP = { 2:"abc", 3:"def", 4:"ghi", 5:"jkl", 6:"mno", 7:"pqrs", 8:"tuv", 9:"wxyz" };

// Forward pass: previous K char ids -> probability over 27 symbols (26 letters + END)
function lmProbs(model, ctx) {
  const { K, EMB, HID, V } = model;
  const x = new Float64Array(K * EMB);
  for (let k = 0; k < K; k++) {
    const id = ctx[k];
    for (let j = 0; j < EMB; j++) x[k * EMB + j] = model.E[id * EMB + j];
  }
  const h = new Float64Array(HID);
  for (let j = 0; j < HID; j++) {
    let s = model.b1[j];
    for (let i = 0; i < K * EMB; i++) s += x[i] * model.W1[i * HID + j];
    h[j] = Math.tanh(s);
  }
  const z = new Float64Array(V);
  let zmax = -Infinity;
  for (let c = 0; c < V; c++) {
    let s = model.b2[c];
    for (let j = 0; j < HID; j++) s += h[j] * model.W2[j * V + c];
    z[c] = s;
    if (s > zmax) zmax = s;
  }
  let sum = 0;
  for (let c = 0; c < V; c++) { z[c] = Math.exp(z[c] - zmax); sum += z[c]; }
  for (let c = 0; c < V; c++) z[c] /= sum;
  return z;
}

function lmContext(model, s) {
  const ids = [];
  for (const ch of s) ids.push(ALPHA_LM.indexOf(ch));
  while (ids.length < model.K) ids.unshift(model.BOS);
  return ids.slice(-model.K);
}

// Beam search over letters that fit the digits, then free continuation until END.
// Returns [{w, lp}] sorted by log-probability, best first.
function lmCandidates(model, digits, opts = {}) {
  const B = opts.beam || 40;
  const maxLen = opts.maxLen || (digits.length + 6);
  const outN = opts.out || 12;
  const L = digits.length;
  let beam = [{ s: "", lp: 0 }];
  const finished = [];
  for (let step = 0; step <= maxLen && beam.length; step++) {
    const next = [];
    for (const st of beam) {
      const p = lmProbs(model, lmContext(model, st.s));
      if (step >= L && step > 0) {
        finished.push({ w: st.s, lp: st.lp + Math.log(p[model.END] + 1e-12) });
      }
      if (step === maxLen) continue;
      const allowed = step < L ? T9_GROUP[digits[step]] : ALPHA_LM;
      for (const ch of allowed) {
        const c = ALPHA_LM.indexOf(ch);
        next.push({ s: st.s + ch, lp: st.lp + Math.log(p[c] + 1e-12) });
      }
    }
    next.sort((a, b) => b.lp - a.lp);
    beam = next.slice(0, B);
  }
  finished.sort((a, b) => b.lp - a.lp);
  return finished.slice(0, outN);
}

if (typeof module !== "undefined") module.exports = { lmProbs, lmContext, lmCandidates };
