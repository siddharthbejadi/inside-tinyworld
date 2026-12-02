// Replay of the REAL 19 Nov 2026 board session (E19 on the STM32N6): side view drawn from the logged servo angles,
// tilt and the chip's two forecasts as small multiples, state bands, play / scrub.
(function () {
  'use strict';
  const L = 0.09, cssv = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();
  class RealReplay {
    constructor(root, data) {
      this.root = root; this.rows = data.rows; this.i = 0; this.playing = false; this.speed = 4;
      root.innerHTML = `<div class="real"><div><canvas class="fig" id="rfig" width="480" height="480" aria-label="Side view of the real robot from its logged joint angles"></canvas>
        <div class="cap">side view drawn from the joint angles the servos reported (left leg solid, right leg faint)</div></div>
        <div><h3>Real robot, 19 Nov 2026 · E19 on the STM32N6 · board log at ~10 Hz</h3>
        <div class="ro"><div><b id="r-t">–</b>time</div><div><b id="r-s">–</b>board state</div><div><b id="r-k">–</b>knees L / R</div>
          <div><b id="r-tilt">–</b>tilt</div><div><b id="r-f" style="color:var(--fall)">–</b>fall head</div><div><b id="r-i" style="color:var(--imag)">–</b>imagined risk</div></div>
        <div class="chart" id="rchart"><svg id="rsvg" role="img" aria-label="Tilt and the chip's fall forecasts over the 120 s session"></svg></div>
        <div class="bar"><button id="rplay" class="close">Play</button><input id="rscrub" type="range" min="0" max="${this.rows.length - 1}" value="0" aria-label="Time in the session">
          <select id="rspeed" aria-label="Replay speed"><option value="1">1×</option><option value="4" selected>4×</option><option value="10">10×</option></select></div>
        <p class="cap">${data.source.replace(/[<>&]/g, '')}</p></div></div>`;
      this.$ = s => root.querySelector(s);
      this.$('#rplay').addEventListener('click', () => this.play(!this.playing));
      this.$('#rscrub').addEventListener('input', e => { this.play(false); this.seek(+e.target.value); });
      this.$('#rspeed').addEventListener('change', e => { this.speed = +e.target.value; });
      this.ro = new ResizeObserver(() => this.chart()); this.ro.observe(this.$('#rchart'));
      this.jump = Math.max(0, this.rows.findIndex(r => r[1] === 'active') - 30);
      this.seek(this.jump);
    }
    play(on) {
      this.playing = on; this.$('#rplay').textContent = on ? 'Pause' : 'Play';
      cancelAnimationFrame(this.raf); if (!on) return;
      let last = performance.now();
      const tick = now => {
        const dt = (now - last) / 1000 * this.speed; last = now;
        const t = this.rows[this.i][0] + dt; let j = this.i; while (j < this.rows.length - 1 && this.rows[j + 1][0] <= t) j++;
        if (j >= this.rows.length - 1) { this.seek(this.rows.length - 1); this.play(false); return; }
        if (j !== this.i) this.seek(j);
        this.raf = requestAnimationFrame(tick);
      };
      this.raf = requestAnimationFrame(tick);
    }
    seek(i) {
      this.i = i; const r = this.rows[i]; this.$('#rscrub').value = i;
      this.$('#r-t').textContent = r[0].toFixed(1) + ' s'; this.$('#r-s').textContent = `${r[1]} · ${r[2]}`;
      this.$('#r-k').textContent = `${r[8][2].toFixed(0)}° / ${r[8][7].toFixed(0)}°`; this.$('#r-tilt').textContent = r[3].toFixed(1) + '°';
      this.$('#r-f').textContent = Math.round(r[6] * 100) + '%'; this.$('#r-i').textContent = Math.round(r[7] * 100) + '%';
      this.figure(r); this.cursor();
    }
    figure(r) {
      const c = this.$('#rfig'), x = c.getContext('2d'), W = c.width, H = c.height, s = 860, ink = cssv('--ink') || '#111', sub = cssv('--sub') || '#777';
      x.clearRect(0, 0, W, H);
      const rad = d => d * Math.PI / 180, legs = [[1, 2, 3], [6, 7, 8]].map(([h, k, a]) => {
        const hh = rad(r[8][h]), kk = rad(r[8][k]), aa = rad(r[8][a]), knee = [-L * Math.sin(hh), -L * Math.cos(hh)];
        const ank = [knee[0] - L * Math.sin(hh + kk), knee[1] - L * Math.cos(hh + kk)], ph = hh + kk + aa;
        const toe = [ank[0] + 0.075 * Math.cos(ph), ank[1] - 0.075 * Math.sin(ph) - 0.02], heel = [ank[0] - 0.035 * Math.cos(ph), ank[1] + 0.035 * Math.sin(ph) - 0.02];
        return { knee, ank, toe, heel };
      });
      const minZ = Math.min(...legs.flatMap(l => [l.toe[1], l.heel[1], l.ank[1] - 0.02]));
      const pitch = rad(r[4] || 0), pts = legs.flatMap(l => [l.toe, l.heel]), pivot = pts.reduce((a, b) => (b[1] < a[1] ? b : a));
      const T = p => { const dx = p[0] - pivot[0], dz = p[1] - pivot[1], cx = Math.cos(pitch), sx = Math.sin(pitch); return [W / 2 + (pivot[0] + dx * cx + dz * sx) * s, H - 30 - ((pivot[1] - minZ) + (-dx * sx + dz * cx)) * s]; };
      x.strokeStyle = sub; x.lineWidth = 2; x.beginPath(); x.moveTo(20, H - 30); x.lineTo(W - 20, H - 30); x.stroke();
      const torso = [[-0.035, 0.0], [0.045, 0.0], [0.045, 0.21], [-0.035, 0.21]].map(T);
      x.fillStyle = cssv('--mem') || '#257de0'; x.globalAlpha = 0.9; x.beginPath(); torso.forEach((p, k) => (k ? x.lineTo(...p) : x.moveTo(...p))); x.closePath(); x.fill(); x.globalAlpha = 1;
      legs.slice().reverse().forEach((l, k) => {
        x.strokeStyle = ink; x.globalAlpha = k === 0 ? 0.35 : 1; x.lineWidth = 16; x.lineCap = 'round'; x.lineJoin = 'round';
        x.beginPath(); x.moveTo(...T([0, 0])); x.lineTo(...T(l.knee)); x.lineTo(...T(l.ank)); x.stroke();
        x.lineWidth = 9; x.beginPath(); x.moveTo(...T(l.heel)); x.lineTo(...T(l.toe)); x.stroke(); x.globalAlpha = 1;
      });
    }
    chart() {
      const svg = this.$('#rsvg'), W = svg.clientWidth, H = svg.clientHeight; if (!W) return;
      const rows = this.rows, t1 = rows[rows.length - 1][0], m = { l: 38, r: 70, t: 8, b: 22 }, gap = 16, h = (H - m.t - m.b - gap) / 2;
      const X = t => m.l + t / t1 * (W - m.l - m.r), Y1 = v => m.t + (1 - v / 20) * h, Y2 = v => m.t + h + gap + (1 - v) * h;
      const bands = []; let s = 0; for (let i = 1; i <= rows.length; i++) if (i === rows.length || rows[i][1] + rows[i][2] !== rows[s][1] + rows[s][2]) { bands.push([rows[s][0], rows[i - 1][0], rows[s][1], rows[s][2]]); s = i; }
      const tone = b => (b[2] !== 'active' ? 'var(--panel)' : b[3] === 'sit' ? 'color-mix(in srgb,var(--lat) 22%,transparent)' : 'color-mix(in srgb,var(--act) 12%,transparent)');
      const line = (k, Y) => rows.map((r, i) => `${i ? 'L' : 'M'}${X(r[0]).toFixed(1)},${Y(Math.min(k === 3 ? 20 : 1, r[k])).toFixed(1)}`).join('');
      const lab = (b) => (b[1] - b[0] > 8 ? `<text x="${X((b[0] + b[1]) / 2)}" y="${m.t + 12}" text-anchor="middle">${b[2] === 'active' ? b[3] : b[2]}</text>` : '');
      svg.innerHTML = bands.map(b => `<rect x="${X(b[0])}" y="${m.t}" width="${Math.max(1, X(b[1]) - X(b[0]))}" height="${2 * h + gap}" fill="${tone(b)}"/>`).join('') + bands.map(lab).join('') +
        `<text x="4" y="${Y1(20) + 4}">20°</text><text x="4" y="${Y1(0)}">0°</text><text x="4" y="${Y2(1) + 4}">1</text><text x="4" y="${Y2(0)}">0</text>
         <path d="${line(3, Y1)}" fill="none" stroke="var(--ink)" stroke-width="1.5"/><text x="${W - m.r + 6}" y="${Y1(rows[rows.length - 1][3]) + 4}">tilt</text>
         <path d="${line(7, Y2)}" fill="none" stroke="var(--imag)" stroke-width="1.5"/><path d="${line(6, Y2)}" fill="none" stroke="var(--fall)" stroke-width="1.5"/>
         <text x="${W - m.r + 6}" y="${Y2(0.75)}" style="fill:var(--fall)">fall head</text><text x="${W - m.r + 6}" y="${Y2(0.45)}" style="fill:var(--imag)">imagined</text>
         ${[0, 30, 60, 90, 120].map(t => `<text x="${X(t)}" y="${H - 4}" text-anchor="middle">${t} s</text>`).join('')}
         <line id="rcur" x1="0" x2="0" y1="${m.t}" y2="${m.t + 2 * h + gap}" stroke="var(--ink)" stroke-width="1.5"/>`;
      this.X = X; this.cursor();
      svg.onpointerdown = svg.onpointermove = e => { if (e.type === 'pointermove' && !e.buttons) return; const r = svg.getBoundingClientRect(), t = (e.clientX - r.left - m.l) / (W - m.l - m.r) * t1; let j = 0; while (j < rows.length - 1 && rows[j][0] < t) j++; this.play(false); this.seek(j); };
    }
    cursor() { const c = this.$('#rcur'); if (c && this.X) { const x = this.X(this.rows[this.i][0]); c.setAttribute('x1', x); c.setAttribute('x2', x); } }
    retheme() { this.chart(); this.seek(this.i); }
  }
  window.RealReplay = RealReplay;
})();
