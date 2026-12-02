// The live TinyWorld flow (Transformer-Explainer style): one box per stage, gradient ribbons drawn between the boxes' real
// positions, values from the running model every few ticks, hover = meaning + real number, linked to the robot and the text.
(function () {
  'use strict';
  const JN = ['hip roll L', 'hip pitch L', 'knee L', 'ankle pitch L', 'ankle roll L', 'hip roll R', 'hip pitch R', 'knee R', 'ankle pitch R', 'ankle roll R'];
  const SK = ['walk', 'stand', 'sit', 'left leg', 'right leg'];
  const GROUPS = [['IMU gravity', 0, 3], ['IMU gyro', 3, 6], ['joint angles', 6, 16, 1], ['joint speeds', 16, 26, 1], ['last command', 26, 36, 1], ['speed, turn', 36, 38],
    ['skill', 38, 43], ['gait clock', 43, 45], ['filter speed', 45, 55, 1], ['filter accel.', 55, 65, 1], ['step time', 65, 66]];
  const cssv = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  const hex = h => { h = (h || '#888').replace('#', ''); if (h.length === 3) h = h.split('').map(c => c + c).join(''); const n = parseInt(h, 16); return [n >> 16 & 255, n >> 8 & 255, n & 255]; };
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
  const cat = (...v) => { const n = v.reduce((s, x) => s + x.length, 0), y = new Float32Array(n); let o = 0; for (const x of v) { y.set(x, o); o += x.length; } return y; };
  const f3 = v => (Math.abs(v) >= 100 ? v.toFixed(1) : v.toFixed(3));

  // layers per stage, with the input each row reads (for the arithmetic shown on hover)
  const LAYERS = {
    encoder: [['enc0', t => t.sym, 'symlog sensors'], ['enc1', t => t.enc0, 'enc0 out'], ['enc2', t => t.enc1, 'enc1 out']],
    memory: [['din0', t => t.deterPrev, 'old memory'], ['din1', t => t.stochPrev, 'old latent'], ['din2', t => t.pa, 'last command'],
      ['dhid', (t, r) => cat(t.deterPrev.subarray((r >> 5) * 32, (r >> 5) * 32 + 32), t.x0, t.x1, t.x2), 'block memory + 3 summaries'], ['dgru', (t, r) => t.hid.subarray(Math.floor(r / 96) * 32, Math.floor(r / 96) * 32 + 32), 'block hidden']],
    latent: [['obs0', t => cat(t.deter, t.emb), 'new memory + summary'], ['obsl', t => t.obs0, 'posterior hidden']],
    actor: [['act0', t => t.ain, 'latent + memory + summary'], ['act1', t => t.act0, 'act0 out'], ['act2', t => t.act1, 'act1 out'], ['actl', t => t.act2, 'act2 out']],
    fall: [['fal0', t => t.ain, 'latent + memory + summary'], ['fall', t => t.fal0, 'fal0 out']],
    imag: [['img0', (t, r, im) => im.steps[0].deter, 'imagined memory (step 1)'], ['img1', (t, r, im) => im.steps[0].a, 'img0 out'], ['imgl', (t, r, im) => im.steps[0].b, 'img1 out'],
      ['con0', (t, r, im) => im.steps[0].feat, 'imagined latent + memory'], ['conl', (t, r, im) => im.steps[0].c0, 'con0 out']]
  };
  const STAGE_NAME = { sensors: 'Sensors', encoder: 'Encoder', memory: 'Memory', latent: 'Latent state', actor: 'Actor', out: 'Joint commands', fall: 'Fall head', imag: 'Imagination', risk: 'Imagined risk' };

  class Flow {
    constructor(root, model, link, tip) {
      this.root = root; this.m = model; this.link = link; this.tip = tip;
      root.innerHTML = `<div class="flow" id="flowbox"><svg class="rib" id="rib" aria-hidden="true"></svg>
        <div class="cmode" role="group" aria-label="What the colours show"><span>Colours show</span><button data-cm="change" aria-pressed="true">change</button><button data-cm="value" aria-pressed="false">value</button></div>
        <div class="cols" id="cols">
          <div class="box" data-stage="sensors" style="--c:var(--sens);grid-row:1 / span 2"><h3><span>Sensors<small>66 numbers, 11 groups</small></span></h3>
            <div class="sem">
              <figure data-tip="Which way the body leans, seen from above: top = forward, right = the robot's right. Rings at 10° and 20°."><svg viewBox="-26 -26 52 52" aria-hidden="true"><circle r="11.5" class="ring"/><circle r="23" class="ring"/><path d="M-25 0H25M0-25V25" class="axis"/><circle id="tdot" r="4"/></svg><figcaption>tilt <b id="v-tl">–</b></figcaption></figure>
              <figure data-tip="The gait clock the walk follows: one turn = one gait cycle. It only turns while walking."><svg viewBox="-26 -26 52 52" aria-hidden="true"><circle r="22" class="ring"/><line id="phand" x1="0" y1="0" x2="0" y2="-19"/><circle r="2.6" class="hub"/></svg><figcaption>step clock <b id="v-ph">–</b></figcaption></figure>
              <figure data-tip="Force from outside, seen from above (top = forward): the rope, your mouse drag, or a push. TinyWorld does not sense it directly, only its effect on the body."><svg viewBox="-26 -26 52 52" aria-hidden="true"><circle r="22" class="ring"/><path id="farrow" d="M0 0"/><circle r="2.6" class="hub"/></svg><figcaption>outside force <b id="v-fo">0 N</b></figcaption></figure>
            </div>
            <div id="srows"></div><div class="cap" id="skey">rows: how much each sensor number moved from its recent average</div></div>
          <div class="box" data-stage="encoder" style="--c:var(--enc)"><h3><span>Encoder<small>3 × 64</small></span><button class="mag" data-mag="encoder" aria-label="Open the encoder weights"><svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true"><circle cx="6.5" cy="6.5" r="4.5" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M10 10l4 4" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg></button></h3>
            <canvas class="strip" data-v="enc0"></canvas><canvas class="strip" data-v="enc1"></canvas><canvas class="strip" data-v="emb"></canvas><div class="cap">symlog → 3 × (Linear, RMSNorm, SiLU) → 64-number summary</div></div>
          <div class="box" data-stage="memory" style="--c:var(--mem)"><h3><span>Memory<small>4 × 32 GRU</small></span><button class="mag" data-mag="memory" aria-label="Open the memory weights"><svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true"><circle cx="6.5" cy="6.5" r="4.5" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M10 10l4 4" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg></button></h3>
            <canvas class="strip" data-v="deterPrev"></canvas><canvas class="strip" data-v="u"></canvas><canvas class="strip" data-v="deter"></canvas><div class="cap">old memory · update gate u · new memory = u·c + (1−u)·old</div>
            <div class="gate" aria-hidden="true"><i id="gate-u"></i><i class="keep"></i></div><div class="cap" id="gate-txt">–</div>
            <canvas class="spark" id="mspark"></canvas><div class="cap" id="mspark-txt">memory change per tick, last 2 s</div></div>
          <div class="box" data-stage="latent" style="--c:var(--lat)"><h3><span>Latent state<small>16 × 8</small></span><button class="mag" data-mag="latent" aria-label="Open the posterior weights"><svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true"><circle cx="6.5" cy="6.5" r="4.5" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M10 10l4 4" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg></button></h3>
            <div class="grid16" id="g16"></div><div class="code" id="code"></div><div class="cap"><b id="lchg">–</b> of 16 slots changed in the last 0.5 s (faint outline = where they were)</div></div>
          <div class="box" data-stage="actor" style="--c:var(--act)"><h3><span>Actor<small>3 × 64 → 20</small></span><button class="mag" data-mag="actor" aria-label="Open the actor weights"><svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true"><circle cx="6.5" cy="6.5" r="4.5" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M10 10l4 4" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg></button></h3>
            <canvas class="strip" data-v="act0"></canvas><canvas class="strip" data-v="act1"></canvas><canvas class="strip" data-v="act2"></canvas><canvas class="strip" data-v="head"></canvas><div class="cap">reads latent + memory + summary (320); first 10 outputs → tanh</div><div class="cap" id="actfor">–</div></div>
          <div style="display:flex;flex-direction:column;gap:12px">
            <div class="box" data-stage="out" style="--c:var(--act)"><h3><span>Joint commands<small>−1…1, left leg | right leg</small></span></h3><div class="jhead"><span>left</span><span></span><span>right</span></div><div id="jrows"></div></div>
            <div class="box" data-stage="fall" style="--c:var(--fall)"><h3><span>Fall head<small>64 → 1</small></span><button class="mag" data-mag="fall" aria-label="Open the fall head weights"><svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true"><circle cx="6.5" cy="6.5" r="4.5" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M10 10l4 4" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg></button></h3><canvas class="strip" data-v="fal0"></canvas><div class="gauge"><b id="gfall">–</b><span class="cap">chance of a fall within 0.5 s (ranking score)</span></div></div>
          </div>
          <div class="box" data-stage="imag" style="--c:var(--imag);grid-column:3 / span 2;grid-row:2"><h3><span>Imagination<small>25 steps · prior + continue head, no sensors</small></span><button class="mag" data-mag="imag" aria-label="Open the imagination weights"><svg viewBox="0 0 16 16" width="15" height="15" aria-hidden="true"><circle cx="6.5" cy="6.5" r="4.5" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M10 10l4 4" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg></button></h3>
            <canvas class="imgrid" id="imgrid" width="25" height="16"></canvas><canvas class="surv" id="surv"></canvas><div class="cap">top: the 16 imagined latent slots over 25 steps · curve: imagined chance of a fall by each step ahead, 0 → 0.5 s</div></div>
          <div class="box" data-stage="risk" style="--c:var(--imag);grid-column:5;grid-row:2;align-self:end"><h3>Imagined risk</h3><div class="gauge"><b id="grisk">–</b><span class="cap">1 − product of the 25 continue chances</span></div></div>
        </div>
        <div class="expand" id="expand"></div></div>`;
      this.$ = s => root.querySelector(s);
      this.srows = this.$('#srows'); this.srows.innerHTML = GROUPS.map((g, k) => `<div class="srow" data-group="${k}"><span>${g[0]}</span><canvas width="${g[2] - g[1]}" height="1"></canvas></div>`).join('');
      this.jrows = this.$('#jrows'); this.jrows.innerHTML = [0, 1, 2, 3, 4].map(k => `<div class="jrow2"><span class="b" data-joint="${k}"><i></i></span><span class="jn">${JN[k].slice(0, -2)}</span><span class="b" data-joint="${k + 5}"><i></i></span></div>`).join('');
      this.jbar = i => this.jrows.querySelector(`.b[data-joint="${i}"]`);
      this.cmode = 'change'; this.simT = 0; this.lhist = []; this.mhist = [];
      root.querySelector('.cmode').addEventListener('click', e => { const b = e.target.closest('[data-cm]'); if (!b) return; this.cmode = b.dataset.cm;
        for (const x of root.querySelectorAll('[data-cm]')) x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); this.$('#skey').textContent = this.cmode === 'change' ? 'rows: how much each sensor number moved from its recent average' : 'rows: the raw sensor numbers, darker = further from zero'; if (this.t) this.update(this.t, this.im, 1e-3, Object.assign({}, this.ex, { snap: false })); });
      this.$('#g16').innerHTML = Array.from({ length: 128 }, (_, i) => `<i data-cell="${i}"></i>`).join('');
      for (const c of root.querySelectorAll('canvas.strip')) { c.height = 1; }
      this.readColors();
      this.bind();
      this.ro = new ResizeObserver(() => this.ribbons()); this.ro.observe(this.$('#flowbox'));
      requestAnimationFrame(() => this.ribbons());
    }
    readColors() { this.col = {}; for (const k of ['sens', 'enc', 'mem', 'lat', 'act', 'fall', 'imag', 'panel', 'ink', 'neg', 'bg']) this.col[k] = hex(cssv('--' + k)); }
    // ---------------------------------------------------------------- ribbons from measured DOM positions
    ribbons() {
      const fb = this.$('#flowbox'), svg = this.$('#rib'); if (!fb.offsetWidth) return;
      const R0 = fb.getBoundingClientRect(), box = s => this.$(`.box[data-stage="${s}"]`).getBoundingClientRect();
      const rel = r => ({ l: r.left - R0.left, r: r.right - R0.left, t: r.top - R0.top, b: r.bottom - R0.top, m: (r.top + r.bottom) / 2 - R0.top, c: (r.left + r.right) / 2 - R0.left });
      const C = { sensors: 'sens', encoder: 'enc', memory: 'mem', latent: 'lat', actor: 'act', out: 'act', fall: 'fall', imag: 'imag', risk: 'imag' };
      const L = [['sensors', 'encoder', 10], ['encoder', 'latent', 8], ['memory', 'latent', 10], ['latent', 'actor', 12], ['actor', 'out', 9], ['latent', 'fall', 6], ['memory', 'imag', 8], ['imag', 'risk', 6]];
      let defs = '', paths = '';
      L.forEach(([a, b, w], k) => {
        const A = rel(box(a)), B = rel(box(b));
        let x1 = A.r, y1 = A.m, x2 = B.l, y2 = B.m;
        if (a === 'memory' && b === 'imag') { x1 = A.c; y1 = A.b; x2 = B.l + 30; y2 = B.t; }
        if (a === 'encoder' && b === 'latent') { y1 = A.b - 10; y2 = B.t + 18; }
        const cx = Math.abs(x2 - x1) * 0.5;
        const d = a === 'memory' && b === 'imag' ? `M${x1},${y1} C${x1},${y1 + 20} ${x2},${y2 - 20} ${x2},${y2}` : `M${x1},${y1} C${x1 + cx},${y1} ${x2 - cx},${y2} ${x2},${y2}`;
        const g = `g${k}`, ca = `rgb(${this.col[C[a]]})`, cb = `rgb(${this.col[C[b]]})`;
        defs += `<linearGradient id="${g}" gradientUnits="userSpaceOnUse" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${ca}"/><stop offset="1" stop-color="${cb}"/></linearGradient>`;
        paths += `<path class="rp" data-a="${a}" data-b="${b}" d="${d}" stroke="url(#${g})" stroke-width="${w}" fill="none" stroke-linecap="round" opacity=".35"/>`;
      });
      // closed loop through the robot: commands -> servos -> physics -> sensors (next tick), over the top
      const O = rel(box('out')), S = rel(box('sensors')), top = 6;
      paths += `<path class="rp loop" data-a="out" data-b="sensors" d="M${O.c},${O.t} C${O.c},${top} ${S.c},${top} ${S.c},${S.t}" stroke="rgb(${this.col.ink})" stroke-width="2" fill="none" opacity=".55"/>
        <text x="${(O.c + S.c) / 2}" y="${top + 10}" text-anchor="middle" font-size="12" font-weight="700" fill="rgb(${this.col.ink})" stroke="rgb(${this.col.bg})" stroke-width="5" paint-order="stroke">every 20 ms: commands → servos → physics → sensors, and round again</text>`;
      const M = rel(box('memory'));
      paths += `<path class="rp loop" data-a="memory" data-b="memory" d="M${M.r - 14},${M.t} C${M.r - 14},${M.t - 16} ${M.l + 14},${M.t - 16} ${M.l + 14},${M.t}" stroke="rgb(${this.col.mem})" stroke-width="2" fill="none" opacity=".8"/>`;
      // what reads what: the actor and the fall head read latent + memory + summary (128 + 128 + 64 = 320 numbers)
      const E = rel(box('encoder')), La = rel(box('latent')), A = rel(box('actor')), F = rel(box('fall'));
      const by = Math.max(E.b, M.b, La.b) + 12, xa = A.c;
      let bus = `<path class="rp" data-a="encoder" data-b="actor" d="M${E.c},${E.b} V${by} H${xa - 6} V${A.b}" stroke="rgb(${this.col.enc})" stroke-width="2.5" fill="none" stroke-linejoin="round" opacity=".35"/>`
        + `<path class="rp" data-a="memory" data-b="actor" d="M${M.c},${M.b} V${by + 6} H${xa + 6} V${A.b}" stroke="rgb(${this.col.mem})" stroke-width="2.5" fill="none" stroke-linejoin="round" opacity=".35"/>`
        + `<path class="rp" data-a="actor" data-b="fall" d="M${xa + 6},${by + 6} H${F.l - 12} V${F.m + 12} H${F.l}" stroke="rgb(${this.col.ink})" stroke-width="1.5" fill="none" stroke-linejoin="round" opacity=".35"/>`
        + `<text x="${(La.c + La.r) / 2}" y="${by + 20}" text-anchor="middle" font-size="12" fill="rgb(${this.col.ink})" opacity=".75">+ memory 128 + summary 64 = 320 numbers → actor and fall head</text>`;
      // groups: what models the world vs what acts on it
      const U = (...ss) => { const r = ss.map(x => rel(box(x))); return { l: Math.min(...r.map(q => q.l)) - 8, t: Math.min(...r.map(q => q.t)) - 8, r: Math.max(...r.map(q => q.r)) + 8, b: Math.max(...r.map(q => q.b)) + 8 }; };
      const gWM = U('encoder', 'memory', 'latent', 'imag'), gPR = U('actor', 'out', 'fall');
      const grp = (g, label) => `<rect x="${g.l}" y="${g.t}" width="${g.r - g.l}" height="${g.b - g.t}" rx="6" fill="rgb(${this.col.panel})" opacity=".7"/><text x="${g.l + 2}" y="${g.t - 5}" font-size="12" font-weight="700" fill="rgb(${this.col.ink})">${label}</text>`;
      const flows = [...paths.matchAll(/<path class="rp( loop)?" data-a="(\w+)" data-b="(\w+)" d="([^"]+)"/g), ...bus.matchAll(/<path class="rp()" data-a="(\w+)" data-b="(\w+)" d="([^"]+)"/g)]
        .map(m => `<path class="fl${m[1] ? ' fl-loop' : ''}" d="${m[4]}"/>`).join('');
      svg.innerHTML = `<defs>${defs}</defs>${grp(gWM, 'World model')}${grp(gPR, 'Policy and risk')}${paths}${bus}${flows}`;
      this.applyLink(this.link.get());
    }
    // ---------------------------------------------------------------- drawing helpers
    // Display smoothing (the robot moves at gait speed; raw 50 Hz values flicker). All smoothing runs on SIMULATED time, so slow
    // motion stays in step with the robot; hover tooltips and the weight arithmetic still show the exact, unsmoothed numbers.
    ema(key, v, tau) {
      const sm = this.sm || (this.sm = {}); let y = sm[key];
      if (!y || y.length !== v.length) { y = sm[key] = Float32Array.from(v); return y; }
      const a = this.snapNow ? 1 : 1 - Math.exp(-this.dt / tau); for (let i = 0; i < v.length; i++) y[i] += a * (v[i] - y[i]);
      return y;
    }
    strip(c, v, colKey, fixed, key) {
      const n = v.length; if (c.width !== n) c.width = n;
      const x = c.getContext('2d'), img = x.createImageData(n, 1), P = this.col.panel, C = this.col[colKey], N = this.col.neg;
      let s = fixed || 1e-9;
      if (!fixed) {                                                  // brightness scale adapts slowly (about 2 s), not every frame
        let m = 1e-9; for (let i = 0; i < n; i++) m = Math.max(m, Math.abs(v[i]));
        const sc = this.sc || (this.sc = {}); sc[key] = this.snapNow ? m : Math.max(m, (sc[key] || m) * Math.exp(-this.dt / 2)); s = sc[key];
      }
      for (let i = 0; i < n; i++) { const a = Math.min(1, Math.abs(v[i]) / s), T = v[i] >= 0 ? C : N, o = 4 * i; for (let k = 0; k < 3; k++) img.data[o + k] = P[k] + (T[k] - P[k]) * a; img.data[o + 3] = 255; }
      x.putImageData(img, 0, 0);
    }
    update(t, im, dt = 0.06, ex = {}) {
      this.t = t; this.im = im; this.ex = ex; this.snapNow = !!ex.snap; this.dt = Math.max(1e-3, dt); if (!this.snapNow) this.simT += this.dt;
      const cm = this.cmode === 'change' && !ex.exact;              // a replay shows the exact recorded values
      // colour by change: distance of each number from its own recent (1 s) average, so steady states look calm and
      // disturbances stand out; colour by value: the smoothed number itself
      const shown = (key, v, tau) => {
        const sm = this.ema(key, v, tau); if (!cm) return sm;
        const base = this.ema(key + '~b', v, 1.0), d = new Float32Array(v.length); for (let i = 0; i < v.length; i++) d[i] = Math.abs(v[i] - base[i]);
        return this.ema(key + '~c', d, 0.35);
      };
      GROUPS.forEach((g, k) => this.strip(this.srows.children[k].querySelector('canvas'), shown('g' + k, t.obs.subarray(g[1], g[2]), 0.35), 'sens', 0, (cm ? 'c' : '') + 'g' + k));
      for (const c of this.root.querySelectorAll('canvas.strip')) {
        const key = c.dataset.v, v = t[key]; if (!v) continue;
        const stage = c.closest('.box').dataset.stage, colKey = { encoder: 'enc', memory: 'mem', actor: 'act', fall: 'fall' }[stage];
        this.strip(c, shown(key, v, 0.45), colKey, key === 'u' && !cm ? 1 : 0, (cm ? 'c' : '') + key);
      }
      // sensors as meanings: tilt seen from above, the gait clock, the outside force
      const gv = this.ema('grav', t.obs.subarray(0, 2), 0.2), gl = Math.hypot(gv[0], gv[1]), th = Math.asin(Math.min(1, gl)) * 180 / Math.PI;
      const rr = Math.min(25, th / 20 * 23), dx = gl > 1e-6 ? -gv[1] / gl : 0, dy = gl > 1e-6 ? -gv[0] / gl : 0;
      const td = this.$('#tdot'); td.setAttribute('cx', (dx * rr).toFixed(2)); td.setAttribute('cy', (dy * rr).toFixed(2)); this.$('#v-tl').textContent = th.toFixed(1) + '°';
      const sk = [0, 1, 2, 3, 4].reduce((m, k) => t.obs[38 + k] > t.obs[38 + m] ? k : m, 0), ph = (Math.atan2(t.obs[43], t.obs[44]) / (2 * Math.PI) + 1) % 1;
      this.$('#phand').setAttribute('transform', `rotate(${(ph * 360).toFixed(1)})`); this.$('#v-ph').textContent = sk === 0 ? Math.round(ph * 100) + '%' : 'still';
      const f = ex.force || [0, 0], fn = Math.hypot(f[0], f[1]), fa = this.$('#farrow');
      const arrow = (x, y) => { const n = Math.hypot(x, y) || 1, ux = x / n, uy = y / n, h = 6; return `M0 0 L${x.toFixed(1)} ${y.toFixed(1)} M${x.toFixed(1)} ${y.toFixed(1)} l${(-h * ux + h * 0.6 * uy).toFixed(1)} ${(-h * uy - h * 0.6 * ux).toFixed(1)} M${x.toFixed(1)} ${y.toFixed(1)} l${(-h * ux - h * 0.6 * uy).toFixed(1)} ${(-h * uy + h * 0.6 * ux).toFixed(1)}`; };
      if (ex.push) { const L = 19; fa.setAttribute('d', arrow(-ex.push[1] / 0.25 * L, -ex.push[0] / 0.25 * L)); this.$('#v-fo').textContent = 'push'; }
      else if (fn > 0.05) { const L = Math.min(20, 6 + fn / 8 * 14); fa.setAttribute('d', arrow(-f[1] / fn * L, -f[0] / fn * L)); this.$('#v-fo').textContent = fn.toFixed(1) + ' N'; }
      else { fa.setAttribute('d', 'M0 0'); this.$('#v-fo').textContent = '0 N'; }
      const skillRow = this.srows.children[6].querySelector('span'); skillRow.textContent = 'skill: ' + SK[sk];
      this.$('#actfor').textContent = 'acting for: ' + SK[sk];
      // memory: how much it writes vs keeps each tick (the update gate), and how much it changed per tick over 2 s
      let um = 0, dm = 0; for (let i = 0; i < t.u.length; i++) { um += t.u[i]; dm += Math.abs(t.deter[i] - t.deterPrev[i]); } um /= t.u.length; dm /= t.u.length;
      const us = this.ema('umean', [um], 0.3)[0]; this.$('#gate-u').style.width = (us * 100).toFixed(1) + '%';
      this.$('#gate-txt').textContent = `writes ${Math.round(us * 100)}% new · keeps ${100 - Math.round(us * 100)}% each tick`;
      if (this.lastT !== t && !ex.exact) { this.mhist.push([this.simT, dm]); this.lastT = t; } while (this.mhist.length && this.mhist[0][0] < this.simT - 2) this.mhist.shift();
      if (ex.mh) this.spark(this.$('#mspark'), ex.mh, ex.tnow - 2, ex.tnow, 'mem'); else this.spark(this.$('#mspark'), this.mhist, this.simT - 2, this.simT, 'mem'); this.$('#mspark-txt').textContent = `memory change per tick, last 2 s · now ${dm.toFixed(3)}`;
      const act = this.ema('action', t.action, 0.15);
      for (const bEl of this.jrows.querySelectorAll('.b')) {
        const i = +bEl.dataset.joint, a = act[i], w = Math.abs(a) * 50, bar = bEl.querySelector('i');
        bar.style.left = (a < 0 ? 50 - w : 50) + '%'; bar.style.width = w + '%';
      }
      // latent: shade = how often the chip KEPT each class over the last ~0.5 s (the real choices, not a re-ranking), plus a faint
      // smoothed probability; outline = the class kept most; faint outline = the class kept most 0.5 s ago (what changed)
      const kept = new Float32Array(128), prob = new Float32Array(128);
      for (let g = 0; g < 16; g++) {
        let mx = -1e9; for (let k = 0; k < 8; k++) mx = Math.max(mx, t.logit[g * 8 + k]);
        let s = 0; const e = []; for (let k = 0; k < 8; k++) { e[k] = Math.exp(t.logit[g * 8 + k] - mx); s += e[k]; }
        for (let k = 0; k < 8; k++) { prob[g * 8 + k] = e[k] / s; kept[g * 8 + k] = t.z[g] === k ? 1 : 0; }
      }
      const kf = this.ema('kept', kept, 0.5), pf = this.ema('prob', prob, 0.5), cells = this.$('#g16').children, Lc = this.col.lat, P = this.col.panel;
      const bs = this.best || (this.best = new Int8Array(16));
      for (let g = 0; g < 16; g++) { let best = bs[g]; for (let k = 0; k < 8; k++) if (kf[g * 8 + k] > kf[g * 8 + best] + 0.2) best = k; bs[g] = best; }
      if (ex.exact) for (let g = 0; g < 16; g++) bs[g] = t.z[g];        // replay: the chip's own choice at that tick
      if (!ex.exact && (this.lastLT !== t || !this.lhist.length)) { this.lastLT = t; this.lhist.push([this.simT, Int8Array.from(bs)]); while (this.lhist.length > 2 && this.lhist[1][0] <= this.simT - 0.5) this.lhist.shift(); }
      const ghost = ex.exact ? bs : this.lhist[0][1]; let changed = 0;
      for (let g = 0; g < 16; g++) {
        if (ghost[g] !== bs[g]) changed++;
        for (let k = 0; k < 8; k++) {
          const c = g * 8 + k, a = Math.min(1, 0.85 * kf[c] + 0.3 * pf[c]), cl = P.map((v, j) => Math.round(v + (Lc[j] - v) * a)), el = cells[c];
          el.style.background = `rgb(${cl})`;
          const on = k === bs[g] && kf[c] > (el._on ? 0.35 : 0.5); el._on = on;
          el.style.outline = on ? `1.5px solid rgb(${this.col.ink})` : 'none';
          el.classList.toggle('ghost', k === ghost[g] && ghost[g] !== bs[g]);
        }
      }
      this.$('#lchg').textContent = ex.exact ? '–' : changed;
      this.codeT = this.snapNow ? 1 : (this.codeT || 0) + this.dt;
      if (this.codeT >= 0.25 || !this.codeShown) { this.codeT = 0; this.codeShown = true; this.$('#code').textContent = 'code ' + t.z.join(' '); }
      this.$('#gfall').textContent = Math.round(this.ema('fall', [t.fall], 0.15)[0] * 100) + '%';
      if (im) {
        const g = new Float32Array(400); im.steps.forEach((st, k) => { for (let j = 0; j < 16; j++) g[j * 25 + k] = 0.2 + 0.8 * st.z[j] / 7; });
        const gs = this.ema('imgrid', g, 0.4); this.riskRaw = im.steps.map(st => 1 - st.surv); this.riskC = this.ema('riskc', this.riskRaw, 0.3);
        const c = this.$('#imgrid'), x = c.getContext('2d'), img = x.createImageData(25, 16), Mc = this.col.imag;
        for (let q = 0; q < 400; q++) { const o = 4 * q; for (let j = 0; j < 3; j++) img.data[o + j] = P[j] + (Mc[j] - P[j]) * gs[q]; img.data[o + 3] = 255; }
        x.putImageData(img, 0, 0);
        this.riskChart();
        this.$('#grisk').textContent = Math.round(this.ema('risk', [im.risk], 0.15)[0] * 100) + '%';
      }
      if (this.expandOpen) this.drawFormula();
    }
    // single-series line at real pixel size: [time, value] pairs between t0 and t1
    spark(cv, h, t0, t1, colKey) {
      const W = cv.clientWidth, H = cv.clientHeight; if (!W) return;
      cv.width = W * devicePixelRatio; cv.height = H * devicePixelRatio; const y = cv.getContext('2d'); y.scale(devicePixelRatio, devicePixelRatio);
      const mx = Math.max(0.06, ...h.map(p => p[1])) * 1.1;
      y.strokeStyle = `rgba(${this.col.ink},.2)`; y.lineWidth = 1; y.beginPath(); y.moveTo(0, H - 0.5); y.lineTo(W, H - 0.5); y.stroke();
      y.strokeStyle = `rgb(${this.col[colKey]})`; y.lineWidth = 2; y.lineJoin = 'round'; y.beginPath();
      h.forEach((p, k) => { const X = (p[0] - t0) / (t1 - t0) * (W - 2) + 1, Y = 2 + (1 - p[1] / mx) * (H - 4); k ? y.lineTo(X, Y) : y.moveTo(X, Y); }); y.stroke();
    }
    // imagined chance of a fall by each step ahead, with a labelled 50% line (solid, recessive) and time labels
    riskChart() {
      const sv = this.$('#surv'), W = sv.clientWidth, H = sv.clientHeight, r = this.riskC; if (!W || !r) return;
      sv.width = W * devicePixelRatio; sv.height = H * devicePixelRatio; const y = sv.getContext('2d'); y.scale(devicePixelRatio, devicePixelRatio);
      const ml = 34, mr = 6, mt = 6, mb = 16, pw = W - ml - mr, ph = H - mt - mb, X = k => ml + k / 24 * pw, Y = v => mt + (1 - v) * ph;
      y.font = '12px Archivo, sans-serif'; y.fillStyle = `rgb(${this.col.ink})`; y.globalAlpha = 0.7; y.textBaseline = 'middle'; y.textAlign = 'right';
      y.fillText('100%', ml - 4, Y(1)); y.fillText('50%', ml - 4, Y(0.5)); y.fillText('0', ml - 4, Y(0));
      y.textBaseline = 'top'; y.textAlign = 'left'; y.fillText('now', ml, mt + ph + 3); y.textAlign = 'right'; y.fillText('+0.5 s', ml + pw, mt + ph + 3); y.globalAlpha = 1;
      y.strokeStyle = `rgba(${this.col.ink},.25)`; y.lineWidth = 1; y.beginPath(); y.moveTo(ml, Y(0) + 0.5); y.lineTo(ml + pw, Y(0) + 0.5); y.stroke();
      y.strokeStyle = `rgba(${this.col.fall},.6)`; y.beginPath(); y.moveTo(ml, Y(0.5) + 0.5); y.lineTo(ml + pw, Y(0.5) + 0.5); y.stroke();
      y.strokeStyle = `rgb(${this.col.imag})`; y.lineWidth = 2; y.lineJoin = 'round'; y.beginPath(); r.forEach((v, k) => k ? y.lineTo(X(k), Y(v)) : y.moveTo(X(k), Y(v))); y.stroke();
      if (this.riskHover != null) { const k = this.riskHover; y.strokeStyle = `rgba(${this.col.ink},.5)`; y.lineWidth = 1; y.beginPath(); y.moveTo(X(k), mt); y.lineTo(X(k), mt + ph); y.stroke();
        y.fillStyle = `rgb(${this.col.imag})`; y.beginPath(); y.arc(X(k), Y(r[k]), 4, 0, 7); y.fill(); }
    }
    // replay support: keep the live smoothing state while a recorded moment is shown, then put it back; reset clears it
    hold() { if (!this.held) this.held = { sm: JSON.parse(JSON.stringify(Object.fromEntries(Object.entries(this.sm || {}).map(([k, v]) => [k, Array.from(v)])))), sc: { ...(this.sc || {}) }, mhist: this.mhist.slice(), lhist: this.lhist.slice(), best: this.best ? Int8Array.from(this.best) : null, simT: this.simT }; }
    release() { const h = this.held; if (!h) return; this.held = null; this.sm = Object.fromEntries(Object.entries(h.sm).map(([k, v]) => [k, Float32Array.from(v)])); this.sc = h.sc; this.mhist = h.mhist; this.lhist = h.lhist; this.best = h.best; this.simT = h.simT; }
    clear() { this.sm = {}; this.sc = {}; this.mhist = []; this.lhist = []; this.best = null; this.lastT = this.lastLT = null; this.held = null; }
    // symbolic ripple for a disturbance: it enters at the sensors and reaches every stage on the next tick
    ripple() { [['sensors'], ['encoder'], ['memory', 'latent'], ['actor', 'out', 'fall']].forEach((st, k) => setTimeout(() => this.mark({ stages: st }, 900), k * 170)); }
    // flowing dots along the wires: speed follows the simulation speed; still when paused
    setAnim(playing, speed) { const fb = this.$('#flowbox'); fb.classList.toggle('paused', !playing); const d = (0.45 / Math.max(0.05, speed)).toFixed(2) + 's'; if (fb.style.getPropertyValue('--fd') !== d) fb.style.setProperty('--fd', d); }
    // Light the rows and boxes an event touched (sensor groups by index, joints 0-9, stage ids), for ms milliseconds.
    mark(m, ms = 4000) {
      const els = [...(m.groups || []).map(k => this.srows.children[k]), ...(m.joints || []).map(i => this.jbar(i)),
        ...(m.stages || []).map(s => this.$(`.box[data-stage="${s}"]`))].filter(Boolean);
      for (const el of els) { el.classList.add('chg'); clearTimeout(el._chg); el._chg = setTimeout(() => el.classList.remove('chg'), ms); }
    }
    // ---------------------------------------------------------------- linking
    applyLink(l) {
      const boxes = this.root.querySelectorAll('.box');
      for (const b of boxes) b.classList.toggle('lit', !!l && l.type === 'stage' && (b.dataset.stage === l.id || (l.id === 'actor' && b.dataset.stage === 'out')));
      for (const r of this.jrows.querySelectorAll('.b')) r.classList.toggle('lit', !!l && l.type === 'joint' && +r.dataset.joint === l.i);
      for (const r of this.srows.children) { const g = GROUPS[+r.dataset.group]; r.classList.toggle('lit', Boolean(l && ((l.type === 'group' && +r.dataset.group === l.i) || (l.type === 'joint' && g[3])))); }
      for (const p of this.root.querySelectorAll('path.rp')) {
        const on = l && l.type === 'stage' && (p.dataset.a === l.id || p.dataset.b === l.id || (l.id === 'actor' && p.dataset.b === 'out'));
        p.setAttribute('opacity', on ? (p.classList.contains('loop') ? '1' : '.8') : (p.classList.contains('loop') ? '.55' : '.35'));
      }
    }
    bind() {
      const root = this.root, tip = this.tip;
      const show = (html, e) => { tip.innerHTML = html; tip.style.display = 'block'; const w = tip.offsetWidth, h = tip.offsetHeight; tip.style.left = Math.min(e.clientX + 14, innerWidth - w - 8) + 'px'; tip.style.top = Math.max(8, e.clientY - h - 10) + 'px'; };
      const hide = () => { tip.style.display = 'none'; };
      root.addEventListener('pointermove', e => {
        const t = this.t; if (!t) return;
        const box = e.target.closest('.box'), jr = e.target.closest('#jrows .b'), sr = e.target.closest('.srow'), cell = e.target.closest('[data-cell]'), fig = e.target.closest('.sem figure');
        if (fig) { this.link.set({ type: 'stage', id: 'sensors' }); show(esc(fig.dataset.tip), e); return; }
        if (e.target.id === 'surv' && this.riskC) {
          const r = e.target.getBoundingClientRect(), k = Math.max(0, Math.min(24, Math.round((e.clientX - r.left - 34) / (r.width - 40) * 24)));
          this.riskHover = k; this.riskChart(); this.link.set({ type: 'stage', id: 'imag' });
          show(`after ${((k + 1) * 0.02).toFixed(2)} s: <b>${Math.round(this.riskRaw[k] * 100)}%</b> imagined chance of a fall by then`, e); return;
        }
        if (this.riskHover != null) { this.riskHover = null; this.riskChart(); }
        if (jr) { const i = +jr.dataset.joint; this.link.set({ type: 'joint', i }); show(`<b>${JN[i]}</b> command ${t.action[i].toFixed(3)}<br>joint target = base pose + 0.3 × ${t.action[i].toFixed(3)} = base ${t.action[i] >= 0 ? '+' : '−'} ${Math.abs(0.3 * t.action[i] * 180 / Math.PI).toFixed(1)}°`, e); return; }
        if (sr) {
          const g = GROUPS[+sr.dataset.group], cv = sr.querySelector('canvas'), r = cv.getBoundingClientRect(), n = g[2] - g[1];
          const i = Math.min(n - 1, Math.max(0, Math.floor((e.clientX - r.left) / r.width * n))), idx = g[1] + i;
          const what = g[3] ? JN[i] : g[0] === 'skill' ? SK[i] : g[0] === 'IMU gravity' || g[0] === 'IMU gyro' ? 'xyz'[i] : g[0] === 'gait clock' ? ['sin', 'cos'][i] : g[0] === 'speed, turn' ? ['speed ×5', 'turn ×1.5'][i] : '';
          this.link.set(g[3] ? { type: 'joint', i } : { type: 'group', i: +sr.dataset.group });
          show(`<b>${g[0]}</b>${what ? ', ' + what : ''} · input ${idx}<br>raw ${f3(t.obs[idx])} → symlog ${f3(t.sym[idx])}`, e); return;
        }
        if (cell) { const c = +cell.dataset.cell, g = c >> 3, k = c & 7; this.link.set({ type: 'stage', id: 'latent' }); show(`latent group ${g + 1}, class ${k}<br>score ${t.logit[c].toFixed(2)}${t.z[g] === k ? ' · <b>kept</b>' : ''}`, e); return; }
        if (e.target.matches('canvas.strip')) {
          const cv = e.target, key = cv.dataset.v, v = t[key], r = cv.getBoundingClientRect(), i = Math.min(v.length - 1, Math.floor((e.clientX - r.left) / r.width * v.length));
          const names = { enc0: 'encoder layer 1', enc1: 'encoder layer 2', emb: 'summary (encoder out)', deterPrev: 'old memory', u: 'update gate u', deter: 'new memory', act0: 'actor layer 1', act1: 'actor layer 2', act2: 'actor layer 3', head: 'actor head', fal0: 'fall head hidden' };
          let extra = '';
          if (key === 'deter' || key === 'deterPrev' || key === 'u') extra = ` · block ${(i >> 5) + 1}, unit ${i & 31}` + (key === 'deter' ? `<br>u ${t.u[i].toFixed(2)} × c ${t.c[i].toFixed(2)} + (1 − u) × old ${t.deterPrev[i].toFixed(2)}` : '');
          if (key === 'head') extra = i < 10 ? ` · ${JN[i]} (before tanh)` : ` · spread for ${JN[i - 10]} (unused on the chip)`;
          this.link.set({ type: 'stage', id: cv.closest('.box').dataset.stage });
          show(`<b>${names[key] || key}</b> [${i}] = ${f3(v[i])}${extra}`, e); return;
        }
        if (box) { this.link.set({ type: 'stage', id: box.dataset.stage }); hide(); return; }
        hide();
      });
      root.addEventListener('pointerleave', () => { hide(); this.link.set(null); if (this.riskHover != null) { this.riskHover = null; this.riskChart(); } });
      root.addEventListener('click', e => { const b = e.target.closest('.mag'); if (b) this.openExpand(b.dataset.mag); if (e.target.closest('.close')) this.closeExpand(); });
    }
    // ---------------------------------------------------------------- expanded view: int8 weights + live arithmetic
    openExpand(stage) {
      const ex = this.$('#expand'), layers = LAYERS[stage]; this.expandOpen = { stage, layer: layers[0][0], row: 0 };
      ex.innerHTML = `<header><h3 style="color:var(--${{ encoder: 'enc', memory: 'mem', latent: 'lat', actor: 'act', fall: 'fall', imag: 'imag' }[stage]})">${STAGE_NAME[stage]}: int8 weights on the chip</h3>
        <button class="close">Close</button></header><p class="cap">Each pixel is one int8 weight (rows = outputs, columns = inputs; colour = sign and size). Each row has its own float scale. Hover a row to compute that output from this tick's real numbers.</p>
        <div class="formula" id="formula">Hover a weight row.</div><div class="wgrid">${layers.map(([n]) => { const L = this.m.L[n]; return `<figure><canvas data-layer="${n}" width="${L.in}" height="${L.out}"></canvas><figcaption>${n} · ${L.out} × ${L.in}${L.norm ? ' · RMSNorm + SiLU' : ''}</figcaption></figure>`; }).join('')}</div>`;
      ex.classList.add('on');
      for (const c of ex.querySelectorAll('canvas[data-layer]')) {
        const n = c.dataset.layer, L = this.m.L[n], q = this.m.a['Q_' + n], x = c.getContext('2d'), img = x.createImageData(L.in, L.out), P = this.col.panel, C = this.col.mem, N = this.col.neg;
        for (let i = 0; i < q.length; i++) { const a = Math.abs(q[i]) / 127, T = q[i] >= 0 ? C : N; for (let k = 0; k < 3; k++) img.data[4 * i + k] = P[k] + (T[k] - P[k]) * a; img.data[4 * i + 3] = 255; }
        x.putImageData(img, 0, 0);
        c.style.aspectRatio = `${L.in} / ${Math.max(L.out, 8)}`; if (L.in < 40) c.style.width = Math.max(90, L.in * 6) + 'px';
        c.addEventListener('pointermove', e => { const r = c.getBoundingClientRect(); this.expandOpen.layer = n; this.expandOpen.row = Math.min(L.out - 1, Math.floor((e.clientY - r.top) / r.height * L.out)); this.drawFormula(); });
      }
      this.drawFormula();
    }
    closeExpand() { this.$('#expand').classList.remove('on'); this.expandOpen = null; }
    drawFormula() {
      const o = this.expandOpen, t = this.t; if (!o || !t) return;
      const L = this.m.L[o.layer], spec = LAYERS[o.stage].find(s => s[0] === o.layer), r = o.row, x = spec[1](t, r, this.im);
      if (!x) return;
      const q = this.m.a['Q_' + o.layer], s = this.m.a['S_' + o.layer][r], b = this.m.a['B_' + o.layer][r];
      let acc = 0; const terms = [];
      for (let i = 0; i < L.in; i++) { const v = q[r * L.in + i] * x[i]; acc += v; terms.push([i, q[r * L.in + i], x[i], v]); }
      terms.sort((A, B) => Math.abs(B[3]) - Math.abs(A[3]));
      const y = b + s * acc;
      this.$('#formula').innerHTML = `<b>${esc(o.layer)} row ${r}</b>: y = b + s · Σ q·x = ${b.toFixed(3)} + ${s.toExponential(2)} × ${acc.toFixed(1)} = <b>${y.toFixed(3)}</b>` +
        `${L.norm ? ' → then RMSNorm and SiLU over the whole row vector' : ''}<br><span class="cap">input: ${esc(spec[2])} (${L.in} numbers). Largest terms q·x: ` +
        terms.slice(0, 4).map(([i, qq, xx]) => `x${i} ${xx.toFixed(2)} × q ${qq}`).join(' · ') + '</span>';
    }
    retheme() { this.readColors(); this.ribbons(); if (this.t) this.update(this.t, this.im, 1e-3, this.ex); if (this.expandOpen) this.openExpand(this.expandOpen.stage); }
  }
  window.Flow = Flow;
  window.FLOW_GROUPS = GROUPS;
})();
