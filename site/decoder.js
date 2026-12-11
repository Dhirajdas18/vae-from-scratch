// The decoder in the browser: same layers as vae/models.py (2 -> 512 -> ReLU -> 784 -> sigmoid).
// Weights arrive as base64 float16, keyed as in PyTorch's decoder state_dict.

function half(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}

export function decodeWeights(w) {
  const p = {};
  for (const [k, { b64 }] of Object.entries(w)) {
    const bin = atob(b64);
    const out = new Float32Array(bin.length / 2);
    for (let i = 0; i < out.length; i++) out[i] = half(bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8));
    p[k] = out;
  }
  return p;
}

function dense(x, W, b, relu) {
  const n = b.length, m = x.length, out = new Float32Array(n);
  for (let o = 0; o < n; o++) {
    let s = b[o];
    for (let i = 0, r = o * m; i < m; i++) s += W[r + i] * x[i];
    out[o] = relu && s < 0 ? 0 : s;
  }
  return out;
}

// z = [z1, z2] -> 784 pixel values in [0, 1]
export function decode(p, z) {
  const h = dense(Float32Array.from(z), p["0.weight"], p["0.bias"], true);
  const l = dense(h, p["2.weight"], p["2.bias"], false);
  return l.map((v) => 1 / (1 + Math.exp(-v)));
}
