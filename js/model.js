// TinyWorld E19 in the browser: a line-by-line port of models/mcu_c/wm_step.c (int8 row-scaled weights, float
// activations, mode latent), keeping every intermediate vector so the page can draw it.
(function (root) {
  const OBS = 66, EMB = 64, DET = 128, HID = 64, ZS = 128, NCAT = 16, NCLS = 8, ACT = 10, G = 4, DG = 32, BIN = DG + 3 * HID;

  function decode(a) {
    const bin = typeof atob === 'function' ? atob(a.b64) : Buffer.from(a.b64, 'base64').toString('binary');
    const u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return a.dtype === 'int8' ? new Int8Array(u8.buffer) : new Float32Array(u8.buffer);
  }
  const sigm = x => 1 / (1 + Math.exp(-x));

  class TinyWorld {
    constructor(doc) {
      this.doc = doc;
      this.L = doc.layers;
      this.a = {};
      for (const k in doc.arrays) this.a[k] = decode(doc.arrays[k]);
      this.reset();
    }
    reset() {
      this.stoch = new Float32Array(ZS); this.deter = new Float32Array(DET); this.prev = new Float32Array(ACT);
    }
    // y = b + s * (q_row . x), rows [r0, r0 + out) of layer nm (block-diagonal layers use r0 > 0)
    lin(nm, x, out, r0 = 0) {
      const q = this.a['Q_' + nm], s = this.a['S_' + nm], b = this.a['B_' + nm], n = x.length, y = new Float32Array(out);
      for (let o = 0; o < out; o++) {
        const R = r0 + o, base = R * n;
        let acc = 0;
        for (let i = 0; i < n; i++) acc += q[base + i] * x[i];
        y[o] = b[R] + s[R] * acc;
      }
      return y;
    }
    rmsSilu(y, nm) {
      const g = this.a['W_' + nm + 'n'];
      let ms = 0;
      for (let i = 0; i < y.length; i++) ms += y[i] * y[i];
      const r = 1 / Math.sqrt(ms / y.length + 1e-4);
      for (let i = 0; i < y.length; i++) { const v = y[i] * r * g[i]; y[i] = v * sigm(v); }
      return y;
    }
    ls(nm, x, out) { return this.rmsSilu(this.lin(nm, x, out), nm); }
    static cat(...vs) { const n = vs.reduce((s, v) => s + v.length, 0), y = new Float32Array(n); let o = 0; for (const v of vs) { y.set(v, o); o += v.length; } return y; }
    static modeOneHot(logit) {
      const st = new Float32Array(ZS), z = new Array(NCAT);
      for (let c = 0; c < NCAT; c++) { let b = 0; for (let k = 1; k < NCLS; k++) if (logit[c * NCLS + k] > logit[c * NCLS + b]) b = k; z[c] = b; st[c * NCLS + b] = 1; }
      return { st, z };
    }
    // rssm.Deter: [deter, stoch, prev action] -> new deter through 4 independent GRU blocks
    deterStep(stoch, deter, prev, t) {
      const pa = prev.map(v => v / Math.max(Math.abs(v), 1));
      const x0 = this.ls('din0', deter, HID), x1 = this.ls('din1', stoch, HID), x2 = this.ls('din2', pa, HID);
      const hid = new Float32Array(DET);
      for (let g = 0; g < G; g++) hid.set(this.lin('dhid', TinyWorld.cat(deter.subarray(g * DG, (g + 1) * DG), x0, x1, x2), DG, g * DG), g * DG);
      this.rmsSilu(hid, 'dhid');
      const r = new Float32Array(DET), c = new Float32Array(DET), u = new Float32Array(DET), dnew = new Float32Array(DET);
      for (let g = 0; g < G; g++) {
        const gru = this.lin('dgru', hid.subarray(g * DG, (g + 1) * DG), 3 * DG, g * 3 * DG);
        for (let j = 0; j < DG; j++) {
          const k = g * DG + j;
          r[k] = sigm(gru[j]); c[k] = Math.tanh(r[k] * gru[DG + j]); u[k] = sigm(gru[2 * DG + j] - 1);
          dnew[k] = u[k] * c[k] + (1 - u[k]) * deter[k];
        }
      }
      if (t) Object.assign(t, { pa, x0, x1, x2, hid, r, c, u });
      return dnew;
    }
    step(obs, first) {
      if (first) this.reset();
      const t = { obs: Float32Array.from(obs), deterPrev: this.deter.slice(), stochPrev: this.stoch.slice(), prev: this.prev.slice() };
      t.sym = this.doc.symlog ? t.obs.map(v => Math.sign(v) * Math.log1p(Math.abs(v))) : t.obs.slice();
      t.enc0 = this.ls('enc0', t.sym, HID); t.enc1 = this.ls('enc1', t.enc0, HID); t.emb = this.ls('enc2', t.enc1, EMB);
      t.deter = this.deterStep(this.stoch, this.deter, this.prev, t);
      t.obs0 = this.ls('obs0', TinyWorld.cat(t.deter, t.emb), HID);
      t.logit = this.lin('obsl', t.obs0, ZS);
      const m = TinyWorld.modeOneHot(t.logit); t.stoch = m.st; t.z = m.z;
      this.stoch = t.stoch; this.deter = t.deter;
      t.ain = TinyWorld.cat(t.stoch, t.deter, t.emb);
      t.act0 = this.ls('act0', t.ain, HID); t.act1 = this.ls('act1', t.act0, HID); t.act2 = this.ls('act2', t.act1, HID);
      t.head = this.lin('actl', t.act2, 2 * ACT);
      t.action = t.head.slice(0, ACT).map(Math.tanh);
      this.prev = t.action.slice();
      t.fal0 = this.ls('fal0', t.ain, HID);
      t.fallLogit = this.lin('fall', t.fal0, 1)[0];
      t.fall = sigm(t.fallLogit);
      return t;
    }
    // imagination: no observation, last action held; risk = 1 - prod P(continue) over H steps
    imagine(H = 25) {
      let stoch = this.stoch.slice(), deter = this.deter.slice(); const act = this.prev.slice();
      const steps = []; let surv = 1;
      for (let k = 0; k < H; k++) {
        deter = this.deterStep(stoch, deter, act);
        const a = this.ls('img0', deter, HID), b = this.ls('img1', a, HID), logit = this.lin('imgl', b, ZS);
        const m = TinyWorld.modeOneHot(logit); stoch = m.st;
        const feat = TinyWorld.cat(stoch, deter), c0 = this.ls('con0', feat, HID);
        const cont = sigm(this.lin('conl', c0, 1)[0]);
        surv *= cont;
        steps.push({ deter: deter.slice(), a, b, logit, z: m.z, stoch, feat, c0, cont, surv });
      }
      return { steps, risk: 1 - surv };
    }
  }
  TinyWorld.dims = { OBS, EMB, DET, HID, ZS, NCAT, NCLS, ACT, G, DG, BIN };
  if (typeof module !== 'undefined') module.exports = TinyWorld; else root.TinyWorld = TinyWorld;
})(typeof window !== 'undefined' ? window : globalThis);
