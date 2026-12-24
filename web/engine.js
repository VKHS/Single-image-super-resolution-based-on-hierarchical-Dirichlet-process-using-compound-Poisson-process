/* Up-scaling with a trained HDP-CPP model: the inference of python/dwt_hdpcpp in plain JavaScript, without libraries.
 *
 * The same steps as Model.upscale (docs/01, Sect. 1.6):
 *   1. LL path:          WZP_s(X) = A_h^T (s X) A_h with the learned filter h;
 *   2. detail bands:     mixture of Gaussian operators on the 5 x 5 neighbourhood of every LR pixel;
 *   3. self-validation:  the gain of every band, measured inside X where the answer is known (relation 2 -> 1);
 *   4. synthesis:        Y = WZP_s(X) + sum_b A_{b_r}^T (rho_b W_b) A_{b_c}.
 *
 * Images are {r, c, d}: rows, columns, Float64Array with the grey values 0..255 row by row.  The heavy part, predictRows,
 * works on any range of rows, so the page spreads it over several workers.  python/tests/test_browser_demo.py runs this
 * file in Node.js and compares it with the Python package.
 */
"use strict";
const HDPCPP = (() => {
  const image = (r, c) => ({ r, c, d: new Float64Array(r * c) });
  const mod = (a, n) => ((a % n) + n) % n;

  // ------------------------------------------------------------------ model: numbers from base64 (float32)
  function bytes(b64) {
    if (typeof Buffer !== "undefined") return new Uint8Array(Buffer.from(b64, "base64"));
    const s = atob(b64), out = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
    return out;
  }
  const floats = b64 => Float64Array.from(new Float32Array(bytes(b64).buffer));

  /* Prepares a model of build.py: per kept sample and atom the constants of the gate and the operators. */
  function decode(m) {
    const { K, S, p, nb } = m, d = p, w = floats(m.weights);
    let at = 0;
    const take = n => w.subarray(at, at += n);
    const fMean = take(d), fStd = take(d), pi0 = take(S * K), mean = take(S * K * d), v = take(S * K * d), B = take(S * K * p * nb);
    const lin = new Float64Array(S * K * d), quad = new Float64Array(S * K * d), cst = new Float64Array(S * K);
    for (let k = 0; k < S * K; k++) {
      let a = Math.log(Math.max(pi0[k], 1e-300));
      for (let i = 0; i < d; i++) {
        const j = k * d + i;
        lin[j] = mean[j] / v[j];
        quad[j] = -0.5 / v[j];
        a -= 0.5 * (mean[j] * mean[j] / v[j] + Math.log(v[j]));
      }
      cst[k] = a;
    }
    return { scale: m.scale, K, S, p, nb, d, patch: m.patch, eps: m.eps, xScale: m.x_scale, wScale: m.w_scale, bank: m.bank, fMean, fStd, lin, quad, cst, B };
  }

  // ------------------------------------------------------------------ s-band wavelet transform, symmetric extension
  /* Index of the sample that tap t of output k reads; the window is centred on the s x s block of pixel k. */
  function table(L, n, s) {
    const K = n / s, off = (L - s) / 2, idx = new Int32Array(K * L);
    for (let k = 0; k < K; k++) for (let t = 0; t < L; t++) {
      const i = mod(s * k + t - off, 2 * n);
      idx[k * L + t] = i >= n ? 2 * n - 1 - i : i;
    }
    return idx;
  }
  function analyseRows(X, f, s) {
    const L = f.length, idx = table(L, X.c, s), Y = image(X.r, X.c / s);
    for (let r = 0; r < X.r; r++) for (let k = 0; k < Y.c; k++) {
      let a = 0;
      for (let t = 0; t < L; t++) a += f[t] * X.d[r * X.c + idx[k * L + t]];
      Y.d[r * Y.c + k] = a;
    }
    return Y;
  }
  function analyseColumns(X, f, s) {
    const L = f.length, idx = table(L, X.r, s), Y = image(X.r / s, X.c);
    for (let k = 0; k < Y.r; k++) for (let t = 0; t < L; t++) {
      const a = f[t], i = idx[k * L + t] * X.c, o = k * X.c;
      for (let c = 0; c < X.c; c++) Y.d[o + c] += a * X.d[i + c];
    }
    return Y;
  }
  function synthesiseRows(Y, f, s, out) {
    const L = f.length, X = out || image(Y.r, Y.c * s), idx = table(L, X.c, s);
    for (let r = 0; r < Y.r; r++) for (let k = 0; k < Y.c; k++) {
      const a = Y.d[r * Y.c + k];
      for (let t = 0; t < L; t++) X.d[r * X.c + idx[k * L + t]] += a * f[t];
    }
    return X;
  }
  function synthesiseColumns(Y, f, s, out) {
    const L = f.length, X = out || image(Y.r * s, Y.c), idx = table(L, X.r, s);
    for (let k = 0; k < Y.r; k++) for (let t = 0; t < L; t++) {
      const a = f[t], i = idx[k * L + t] * X.c, o = k * X.c;
      for (let c = 0; c < X.c; c++) X.d[i + c] += a * Y.d[o + c];
    }
    return X;
  }
  const detailKeys = s => {
    const out = [];
    for (let i = 0; i < s; i++) for (let j = 0; j < s; j++) if (i || j) out.push([i, j]);
    return out;
  };
  /* Detail bands of an image, one after the other in one array: the order of detailKeys. */
  function analyseDetails(X, bank, s) {
    const n = X.r * X.c / (s * s), out = new Float64Array(n * (s * s - 1)), rows = bank.map(f => analyseRows(X, f, s));
    detailKeys(s).forEach(([i, j], b) => out.set(analyseColumns(rows[j], bank[i], s).d, b * n));
    return out;
  }
  function synthesiseDetails(v, bank, s, r, c) {
    const n = r * c, Y = image(r * s, c * s);
    for (let j = 0; j < s; j++) {
      const P = image(r * s, c);
      detailKeys(s).forEach(([i, jj], b) => { if (jj === j) synthesiseColumns({ r, c, d: v.subarray(b * n, (b + 1) * n) }, bank[i], s, P); });
      synthesiseRows(P, bank[j], s, Y);
    }
    return Y;
  }
  function waveletZeroPadding(X, h, s) {
    const Y = synthesiseRows(synthesiseColumns(X, h, s), h, s);
    for (let i = 0; i < Y.d.length; i++) Y.d[i] *= s;
    return Y;
  }
  function coarse(X, h, s) {
    const C = analyseColumns(analyseRows(X, h, s), h, s);
    for (let i = 0; i < C.d.length; i++) C.d[i] /= s;
    return C;
  }

  // ------------------------------------------------------------------ the true details of a known relation
  const dot = (a, b) => { let t = 0; for (let i = 0; i < a.length; i++) t += a[i] * b[i]; return t; };
  /* Least-squares detail coefficients of the residual X - WZP(C): conjugate gradients from the analysis coefficients. */
  function trueDetails(X, C, model, iterations = 10) {
    const { bank, scale: s } = model, W = waveletZeroPadding(C, bank[0], s), R = image(X.r, X.c);
    for (let i = 0; i < R.d.length; i++) R.d[i] = X.d[i] - W.d[i];
    const normal = v => analyseDetails(synthesiseDetails(v, bank, s, C.r, C.c), bank, s);
    const x = analyseDetails(R, bank, s), q = normal(x), r = x.map((t, i) => t - q[i]), p = r.slice();
    let rs = dot(r, r);
    for (let it = 0; it < iterations && rs > 1e-20; it++) {
      const Ap = normal(p), a = rs / dot(p, Ap);
      for (let i = 0; i < x.length; i++) { x[i] += a * p[i]; r[i] -= a * Ap[i]; }
      const next = dot(r, r), g = next / rs;
      for (let i = 0; i < p.length; i++) p[i] = r[i] + g * p[i];
      rs = next;
    }
    return x;
  }

  // ------------------------------------------------------------------ mixture of Gaussian operators
  /* Detail bands predicted for the rows r0 <= r < r1 of the coarse image C: Float64Array (bands, rows, columns). */
  function predictRows(C, model, r0, r1) {
    const { K, S, p, nb, d, patch: P, eps, xScale, wScale, fMean, fStd, lin, quad, cst, B } = model;
    const h = P >> 1, n = (r1 - r0) * C.c, out = new Float64Array(n * nb), z = new Float64Array(p), f = new Float64Array(d);
    const lg = new Float64Array(K), row = new Int32Array(P), sum = new Float64Array(nb);
    const fold = (i, m) => { i = mod(i, 2 * m); return i >= m ? 2 * m - 1 - i : i; };
    const cols = new Int32Array(C.c * P);
    for (let c = 0; c < C.c; c++) for (let t = 0; t < P; t++) cols[c * P + t] = fold(c + t - h, C.c);
    for (let r = r0, i = 0; r < r1; r++) {
      for (let t = 0; t < P; t++) row[t] = fold(r + t - h, C.r) * C.c;
      for (let c = 0; c < C.c; c++, i++) {
        let mean = 0, norm = 0, q = 0;
        for (let a = 0; a < P; a++) for (let b = 0; b < P; b++) mean += z[q++] = C.d[row[a] + cols[c * P + b]];
        mean /= P * P;
        for (q = 0; q < P * P; q++) { z[q] -= mean; norm += z[q] * z[q]; }
        norm = Math.sqrt(norm);
        for (q = 0; q < P * P; q++) f[q] = (z[q] / (norm + eps) - fMean[q]) / fStd[q];
        f[q] = (Math.log(eps + norm) - fMean[q]) / fStd[q];
        for (q = 0; q < P * P; q++) z[q] /= xScale;
        z[q] = 1;
        for (let s = 0; s < S; s++) {
          let top = -Infinity, total = 0;
          for (let k = 0; k < K; k++) {
            const o = (s * K + k) * d;
            let a = cst[s * K + k];
            for (let t = 0; t < d; t++) a += f[t] * (lin[o + t] + f[t] * quad[o + t]);
            lg[k] = a;
            if (a > top) top = a;
          }
          sum.fill(0);
          for (let k = 0; k < K; k++) {
            if (lg[k] < top - 32) continue;                       // a weight below 1e-14
            const w = Math.exp(lg[k] - top), o = (s * K + k) * p * nb;
            total += w;
            for (let t = 0; t < p; t++) for (let b = 0; b < nb; b++) sum[b] += w * z[t] * B[o + t * nb + b];
          }
          for (let b = 0; b < nb; b++) out[b * n + i] += sum[b] / total * wScale / S;
        }
      }
    }
    return out;
  }

  /* Least-squares gain of every band, between 0 and 1: <P, T> / <P, P>. */
  function gains(P, T, nb) {
    const n = P.length / nb, rho = [];
    for (let b = 0; b < nb; b++) {
      const p = P.subarray(b * n, (b + 1) * n), pp = dot(p, p);
      rho.push(pp > 0 ? Math.min(1, Math.max(0, dot(p, T.subarray(b * n, (b + 1) * n)) / pp)) : 0);
    }
    return rho;
  }

  /* Symmetric padding below and to the right up to a multiple of s; `crop` undoes it. */
  function pad(X, s) {
    const r = Math.ceil(X.r / s) * s, c = Math.ceil(X.c / s) * s, Y = image(r, c);
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++)
      Y.d[i * c + j] = X.d[(i < X.r ? i : 2 * X.r - 1 - i) * X.c + (j < X.c ? j : 2 * X.c - 1 - j)];
    return Y;
  }
  function crop(X, r, c) {
    const Y = image(r, c);
    for (let i = 0; i < r; i++) Y.d.set(X.d.subarray(i * X.c, i * X.c + c), i * c);
    return Y;
  }

  /* Y = WZP_s(X) + the gained detail bands P of the padded image X. */
  function synthesise(X, P, rho, model) {
    const { bank, scale: s, nb } = model, n = X.r * X.c, v = new Float64Array(P.length);
    for (let b = 0; b < nb; b++) for (let i = b * n; i < (b + 1) * n; i++) v[i] = rho[b] * P[i];
    const Y = waveletZeroPadding(X, bank[0], s), D = synthesiseDetails(v, bank, s, X.r, X.c);
    for (let i = 0; i < Y.d.length; i++) Y.d[i] += D.d[i];
    return Y;
  }

  /* Everything in one thread; returns the image (not rounded) and the gains. */
  function upscale(X, model) {
    const s = model.scale, Xp = pad(X, s), C = coarse(Xp, model.bank[0], s);
    const T = trueDetails(Xp, C, model), rho = gains(predictRows(C, model, 0, C.r), T, model.nb);
    return { image: crop(synthesise(Xp, predictRows(Xp, model, 0, Xp.r), rho, model), s * X.r, s * X.c), rho };
  }

  // ------------------------------------------------------------------ MATLAB's imresize, bicubic
  function resizeTable(n, m, scale) {
    const width = scale < 1 ? 4 / scale : 4, P = Math.ceil(width) + 2, idx = new Int32Array(m * P), w = new Float64Array(m * P);
    const cubic = x => { x = Math.abs(x); return x <= 1 ? (1.5 * x - 2.5) * x * x + 1 : x <= 2 ? ((-0.5 * x + 2.5) * x - 4) * x + 2 : 0; };
    for (let i = 0; i < m; i++) {
      const u = (i + 1) / scale + 0.5 * (1 - 1 / scale), left = Math.floor(u - width / 2);
      let total = 0;
      for (let t = 0; t < P; t++) total += w[i * P + t] = scale < 1 ? scale * cubic(scale * (u - left - t)) : cubic(u - left - t);
      for (let t = 0; t < P; t++) {
        const j = mod(left + t - 1, 2 * n);
        idx[i * P + t] = j >= n ? 2 * n - 1 - j : j;
        w[i * P + t] /= total;
      }
    }
    return { P, idx, w };
  }
  function resize(X, scale) {
    const r = Math.ceil(X.r * scale - 1e-9), c = Math.ceil(X.c * scale - 1e-9), A = image(r, X.c), Y = image(r, c);
    const R = resizeTable(X.r, r, scale), Q = resizeTable(X.c, c, scale);
    for (let i = 0; i < r; i++) for (let t = 0; t < R.P; t++) {
      const w = R.w[i * R.P + t], o = R.idx[i * R.P + t] * X.c;
      if (w) for (let j = 0; j < X.c; j++) A.d[i * X.c + j] += w * X.d[o + j];
    }
    for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) {
      let a = 0;
      for (let t = 0; t < Q.P; t++) a += Q.w[j * Q.P + t] * A.d[i * X.c + Q.idx[j * Q.P + t]];
      Y.d[i * c + j] = a;
    }
    return Y;
  }

  // ------------------------------------------------------------------ 8 bits, colour, PSNR
  const round8 = X => ({ r: X.r, c: X.c, d: X.d.map(x => Math.min(255, Math.max(0, Math.sign(x) * Math.floor(Math.abs(x) + 0.5)))) });
  /* RGBA bytes -> Y, Cb, Cr of BT.601 (MATLAB rgb2ycbcr, 16..235 for the luma), not rounded. */
  function fromRGBA(a, r, c) {
    const Y = image(r, c), U = image(r, c), V = image(r, c);
    for (let i = 0; i < r * c; i++) {
      const R = a[4 * i], G = a[4 * i + 1], B = a[4 * i + 2];
      Y.d[i] = 16 + (65.481 * R + 128.553 * G + 24.966 * B) / 255;
      U.d[i] = 128 + (-37.797 * R - 74.203 * G + 112 * B) / 255;
      V.d[i] = 128 + (112 * R - 93.786 * G - 18.214 * B) / 255;
    }
    return [Y, U, V];
  }
  function toRGBA(Y, U, V) {
    const out = new Uint8ClampedArray(4 * Y.d.length);
    for (let i = 0; i < Y.d.length; i++) {
      const y = 1.16438356164 * (Y.d[i] - 16), u = U.d[i] - 128, v = V.d[i] - 128;            // the inverse matrix
      out[4 * i] = Math.floor(y + 3.0112439733e-7 * u + 1.5960268873 * v + 0.5);
      out[4 * i + 1] = Math.floor(y - 0.39176253994 * u - 0.81296829216 * v + 0.5);
      out[4 * i + 2] = Math.floor(y + 2.0172326396 * u + 3.0542617453e-6 * v + 0.5);
      out[4 * i + 3] = 255;
    }
    return out;
  }
  /* PSNR without a border of `b` pixels, the protocol of the super-resolution benchmarks. */
  function psnr(A, B, b) {
    let e = 0;
    for (let i = b; i < A.r - b; i++) for (let j = b; j < A.c - b; j++) e += (A.d[i * A.c + j] - B.d[i * A.c + j]) ** 2;
    return e ? 10 * Math.log10(255 * 255 * (A.r - 2 * b) * (A.c - 2 * b) / e) : Infinity;
  }

  return { image, decode, table, coarse, trueDetails, predictRows, gains, pad, crop, synthesise, upscale, resize, round8, fromRGBA, toRGBA, psnr };
})();
if (typeof module !== "undefined") module.exports = HDPCPP;
