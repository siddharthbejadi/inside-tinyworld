// Page glue: live MuJoCo robot driven like SHARANG OS (TinyWorld E19 for stand / sit / one leg, teacher for walking,
// a 25-step forecast every 0.1 s), the linked flow, the real-session replay and the story chapters.
import loadMujoco from '../vendor/mujoco.js';
const $ = id => document.getElementById(id);
const SKILL = { walk: 0, stand: 1, sit: 2, one_leg_left: 3, one_leg_right: 4 };
const SKILL_NAME = ['walking', 'standing', 'sitting', 'standing on the left leg', 'standing on the right leg'];
const JOINT_NAME = ['hip roll', 'hip pitch', 'knee', 'ankle pitch', 'ankle roll'];
const PUSH = { fwd: [0.25, 0], back: [-0.25, 0], left: [0, 0.25], right: [0, -0.25] };
const BODIES = ['world', 'torso', 'hip_L', 'thigh_L', 'shank_L', 'ankle_L', 'foot_L', 'hip_R', 'thigh_R', 'shank_R', 'ankle_R', 'foot_R'];

const link = (() => { let cur = null; const fns = []; return { get: () => cur, set(v) { if (JSON.stringify(v) === JSON.stringify(cur)) return; cur = v; fns.forEach(f => f(v)); }, on(f) { fns.push(f); } }; })();
const tip = $('tip');
const S = { speed: 1, hm: { tilt: 0, fall: 0, risk: 0 }, lastFlowTick: 0, lastHudTick: 0, lastA: null, paused: false, tinyWalk: false, ropeSlider: 0, drag: null, handle: null, push: null, im: null, t: null, tick: 0, fellAt: null, pendingSkill: null, first: true, chapter: 0, wantWalk: false, standSince: 0, afterStand: null };
let env, wm, view, flow, real, o;

// ---------------------------------------------------------------- story chapters, refs, actions
const chaps = [...document.querySelectorAll('.chap')];
$('toc').innerHTML = chaps.map((c, i) => `<button data-i="${i}" aria-current="false" aria-label="Step ${i + 1}: ${c.dataset.title}"><b>${i + 1}</b><span>${c.dataset.title}</span></button>`).join('');
chaps.forEach((c, i) => c.insertAdjacentHTML('afterbegin', `<p class="kicker">Step ${i + 1} of ${chaps.length}</p>`));
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
function focusFlow(stage) {                                       // one step = one visual state: bring its part of the diagram into view
  const lw = $('lower'), box = stage && document.querySelector(`#p-flow .box[data-stage="${stage}"]`);
  if (!box) { lw.scrollTo({ top: 0, left: 0 }); return; }
  const r = box.getBoundingClientRect(), R0 = lw.getBoundingClientRect();
  lw.scrollTo({ top: Math.max(0, r.top - R0.top + lw.scrollTop - 50), left: Math.max(0, r.left - R0.left + lw.scrollLeft - 30), behavior: reduced ? 'auto' : 'smooth' });
  if (flow) flow.mark({ stages: stage === 'imag' ? ['imag', 'risk'] : [stage] }, 2500);
}
function showChapter(i) {
  i = Math.max(0, Math.min(chaps.length - 1, i));
  chaps.forEach((c, k) => c.classList.toggle('on', k === i));
  [...$('toc').children].forEach((b, k) => { b.setAttribute('aria-current', k === i ? 'true' : 'false'); b.classList.toggle('done', k < i); });
  const id = chaps[i].dataset.ch, panel = id === 'learn' ? 'p-learn' : id === 'real' ? 'p-real' : 'p-flow';
  for (const p of document.querySelectorAll('.panel')) p.classList.toggle('on', p.id === panel);
  $('evbar').classList.toggle('off', panel !== 'p-flow'); if (panel !== 'p-flow') endInspect();
  $('lower').scrollTop = 0;
  if (panel === 'p-flow' && flow) requestAnimationFrame(() => { flow.ribbons(); focusFlow(chaps[i].dataset.focus); });
  if (S.chapter !== i && innerWidth > 800) $('toc').scrollIntoView({ block: 'nearest' });
  if (panel === 'p-real' && real) requestAnimationFrame(() => real.chart());
  if (location.hash.slice(1) !== id) history.replaceState(null, '', '#' + id);
  S.chapter = i;
}
$('toc').addEventListener('click', e => { const b = e.target.closest('button'); if (b) showChapter(+b.dataset.i); });
$('prev').addEventListener('click', () => showChapter(S.chapter - 1));
$('next').addEventListener('click', () => showChapter(S.chapter + 1));
addEventListener('hashchange', () => { const k = chaps.findIndex(c => c.dataset.ch === location.hash.slice(1)); if (k >= 0) showChapter(k); });
showChapter(Math.max(0, chaps.findIndex(c => c.dataset.ch === location.hash.slice(1))));

const parseRef = s => { const [type, v] = s.split(':'); return type === 'joint' ? { type, i: +v } : { type, id: v }; };
// plain-words definitions, shown where the word is (no separate glossary)
const GLOSS = {
  wm: 'World model: a network that learns how the robot and its surroundings behave, so it can predict what happens next.',
  'stage:sensors': 'Sensors: 66 numbers each tick: which way is down, how fast it turns, joint angles and speeds, the last command, the skill asked for and the step clock.',
  'stage:encoder': 'Encoder: three small layers that squeeze the 66 sensor numbers into a 64-number summary.',
  'stage:memory': 'Memory: 128 numbers the brain carries from one tick to the next, so it knows what just happened.',
  'stage:latent': 'Latent state: a short code for the situation now: 16 slots, each picking 1 of 8 options.',
  'stage:actor': 'Actor: turns the code and the memory into the 10 motor targets.',
  'stage:fall': 'Fall head: the chance of a fall within the next 0.5 s, read from the same numbers the actor uses.',
  'stage:imag': 'Imagination: the brain runs its memory 25 ticks (0.5 s) ahead without sensors and adds up the chance of a fall.',
  'joint:0': 'Hip roll: swings the leg out to the side.', 'joint:1': 'Hip pitch: swings the leg forward and back.', 'joint:2': 'Knee: bends the leg.',
  'joint:3': 'Ankle pitch: tips the foot toes up or down.', 'joint:4': 'Ankle roll: tips the foot onto its inner or outer edge.'
};
function gloss(r) {
  const txt = GLOSS[r.dataset.gloss || r.dataset.ref]; if (!txt) return;
  tip.textContent = txt; tip.style.display = 'block';
  const b = r.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.max(8, Math.min(b.left, innerWidth - w - 8)) + 'px'; tip.style.top = (b.top - h - 8 < 8 ? b.bottom + 8 : b.top - h - 8) + 'px';
}
document.addEventListener('pointerover', e => { const r = e.target.closest('.ref'); if (r) { link.set(parseRef(r.dataset.ref)); gloss(r); } });
document.addEventListener('pointerout', e => { if (e.target.closest('.ref')) { link.set(null); tip.style.display = 'none'; } });
document.addEventListener('focusin', e => { const r = e.target.closest('.ref'); if (r) { link.set(parseRef(r.dataset.ref)); gloss(r); } });
document.addEventListener('focusout', e => { if (e.target.closest('.ref')) tip.style.display = 'none'; });
link.on(l => {
  for (const r of document.querySelectorAll('.ref')) {
    const v = parseRef(r.dataset.ref), on = !!l && v.type === l.type && (v.type === 'joint' ? v.i % 5 === l.i % 5 : v.id === l.id || (v.id === 'actor' && l.id === 'out'));
    r.classList.toggle('lit', on);
  }
  if (view) view.highlight(l);
  if (flow) flow.applyLink(l);
});
document.addEventListener('click', e => {
  const b = e.target.closest('[data-act]'); if (!b) return;
  const [k, v] = b.dataset.act.split(':');
  if (k === 'skill') setSkill(v); else if (k === 'push') push(v); else if (k === 'rope') { $('rope').value = v; setRope(+v, true); }
  else if (k === 'tinywalk') { setTinyWalk(!S.tinyWalk); if (S.tinyWalk) setSkill('walk'); else setSkill('stand'); } else if (k === 'reset') reset();
  else if (k === 'speed') setSpeed(+v); else if (k === 'mag' && flow) { showLower('p-flow'); flow.openExpand(v); } else if (k === 'realplay' && real) real.play(true);
  const w = b.closest('.try')?.dataset.watch;                       // point at what to watch
  const el = w && { view: $('view'), feet: $('feet'), meters: $('meters'), flow: $('lower'), real: $('p-real') }[w];
  if (el) { if (w === 'feet') setFeet(true); el.classList.remove('watching'); void el.offsetWidth; el.classList.add('watching'); setTimeout(() => el.classList.remove('watching'), 3400); }
  if (innerWidth <= 800 && b.closest('.story')) (w === 'real' || w === 'flow' ? $('lower') : $('view')).scrollIntoView({ block: 'start', behavior: reduced ? 'auto' : 'smooth' });
});
function showLower(id) { for (const p of document.querySelectorAll('.panel')) p.classList.toggle('on', p.id === id); }
function setTinyWalk(on) { S.tinyWalk = on; for (const b of document.querySelectorAll('[data-act="tinywalk"]')) { b.setAttribute('aria-pressed', on ? 'true' : 'false'); b.textContent = on ? 'Back to the teacher' : 'Let TinyWorld walk'; } }
function setSpeed(x) { S.speed = x; $('speed').value = String(x); }
function setFeet(on) { $('feet').classList.toggle('off', !on); $('feet-t').setAttribute('aria-expanded', on ? 'true' : 'false'); $('view').classList.toggle('feet-open', on); }
$('feet-t').addEventListener('click', () => setFeet($('feet').classList.contains('off')));
setFeet(innerWidth >= 1100 && $('view').clientHeight >= 400);
$('speed').addEventListener('change', e => setSpeed(+e.target.value));

// ---------------------------------------------------------------- controls
function setSkill(name) {
  const k = SKILL[name]; if (k === undefined) return; endInspect();
  for (const b of document.querySelectorAll('[data-skill]')) b.setAttribute('aria-pressed', b.dataset.skill === name ? 'true' : 'false');
  if (!env) return;
  S.afterStand = null;
  if (k === SKILL.walk) {                                     // as SHARANG OS: a walk starts only after 3 s of standing
    S.wantWalk = true;
    if (env.skill === SKILL.walk) { if (S.pendingSkill !== null) S.pendingSkill = SKILL.stand; return; }   // stopping: stand, then walk again
    if (env.skill !== SKILL.stand) { env.setCommand(SKILL.stand, 0, 0, env.s.STEP_T_WALK); S.standSince = S.tick; }
    return;
  }
  S.wantWalk = false;
  // = supervisor.c: any other skill ends a walk (speed 0, stand once both feet are down); the new skill follows after a short stand
  if (env.skill === SKILL.walk) { env.vx = 0; S.pendingSkill = k; return; }
  S.pendingSkill = null;
  if (k === SKILL.stand && env.skill !== SKILL.stand) S.standSince = S.tick;
  env.setCommand(k, 0, 0, env.s.STEP_T_WALK);
}
function torsoYaw() { const q = env.data.qpos; return Math.atan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] * q[5] + q[6] * q[6])); }
function startWalk() {                                        // = supervisor.c: set_phase 0.05 ("right leg lifts first"),
  env.setCommand(SKILL.walk, env.P.vNom * WALK_SPEED, 0, env.s.STEP_T_WALK);   // then the brain reads the sensors with the new clock
  S.yaw0 = torsoYaw();                                         // heading to hold while walking
  S.readyN = S.ready = Math.round((env.s.WALK_READY_S || 0) / 0.02);   // 'get ready' first (crouch + weight shift, feet down), then step
  env.P.phase = S.ready ? READY_PH0 : env.s.WALK_PHASE0; o = env.observe(); S.wantWalk = false;
}
const READY_PH0 = 0.0148, ZERO10 = new Float64Array(10);           // gait clock in the middle of double support (both feet meant to be down)
function push(dir) { const p = PUSH[dir]; if (!p || !env) return; endInspect(); S.push = p; S.pushVis = { v: p, until: S.tick + 25 }; if (view) view.pushArrow(p[0], p[1]); evStart('push', `You pushed it ${DIRN[dir]}`, 30); }
function setRope(n, announce) {
  const was = S.ropeSlider; S.ropeSlider = n; $('ropev').textContent = n + ' N';
  if (announce) endInspect();
  if (announce && env && n !== was) evStart('rope', n > 0 ? `Rope pulling ${n} N from behind` : 'You let go of the rope', 50);
}
function reset() {
  if (!env) return; endInspect();
  setSkill('stand'); env.setCommand(SKILL.stand, 0, 0, env.s.STEP_T_WALK);
  o = env.reset(0); wm.reset(); S.first = true; S.fellAt = null; S.tick = 0; S.im = null; S.pendingSkill = null; S.wantWalk = false; S.standSince = 0; S.afterStand = null;
  S.lastFlowTick = S.lastHudTick = 0; setTinyWalk(false); evReset(); REC.buf = []; S.pushVis = null; $('rope').value = 0; setRope(0); S.drag = null;   // a reset also lets go of the rope
  $('evcap').classList.remove('on', 'fell');
}
for (const b of document.querySelectorAll('[data-skill]')) b.addEventListener('click', () => setSkill(b.dataset.skill));
for (const b of document.querySelectorAll('[data-push]')) b.addEventListener('click', () => push(b.dataset.push));
$('rope').addEventListener('input', e => setRope(+e.target.value));
$('rope').addEventListener('change', e => { const n = +e.target.value; S.ropeSlider = -1; setRope(n, true); });
$('reset').addEventListener('click', reset);
$('pause').addEventListener('click', e => { if (S.inspect) { endInspect(); S.paused = false; syncPause(); return; } S.paused = !S.paused; e.target.setAttribute('aria-pressed', S.paused ? 'true' : 'false'); e.target.textContent = S.paused ? 'Resume' : 'Pause'; });

// ---------------------------------------------------------------- feet and motors readout
// Weight per foot and its pressure point from the contact forces (cfrc_ext); motor load = joint torque / 2.9 N·m servo maximum,
// the same unit the real servos report (load_pct in SHARANG OS).
const LOADS = [['knee', 2], ['ankle pitch', 3], ['ankle roll', 4], ['hip roll', 0]], TMAX = 2.9;
const fsm = { w: 0.5, cop: [[0, 0], [0, 0]], load: new Float64Array(10), air: [0, 0], step: [0, 0], len: [0, 0], x0: [0, 0], y0: [0, 0] };
function feetSetup() {
  $('loads').insertAdjacentHTML('beforeend', LOADS.map(([n, j]) =>
    `<span>${n}</span><span class="lbar"><i id="ld-${j}"></i><b></b></span><span class="lbar"><i id="ld-${j + 5}"></i><b></b></span>`).join(''));
}
function feetRead() {
  const m = env.model, d = env.data; mj.mj_rnePostConstraint(m, d);
  return [0, 1].map(f => {
    const b = env.foot[f], w = d.cfrc_ext.subarray(6 * b, 6 * b + 6), rt = m.body_rootid[b];
    const cx = d.subtree_com[3 * rt], cy = d.subtree_com[3 * rt + 1], cz = d.subtree_com[3 * rt + 2], Fz = w[5];
    if (Fz < 0.5) return { fz: Math.max(0, Fz), x: NaN, y: NaN };
    const px = cx + (-cz * w[3] - w[1]) / Fz, py = cy + (w[0] - cz * w[4]) / Fz;           // pressure point on the floor (z = 0)
    const g = env.sole[f], R = d.geom_xmat.subarray(9 * g, 9 * g + 9), dx = px - d.geom_xpos[3 * g], dy = py - d.geom_xpos[3 * g + 1];
    return { fz: Fz, x: (R[0] * dx + R[3] * dy) * 1000, y: (f === 0 ? 1 : -1) * (R[1] * dx + R[4] * dy) * 1000 };   // mm: +x toe, +y outer edge
  });
}
function feetHud() {
  const F = feetRead(), tot = F[0].fz + F[1].fz, a = 0.2;
  if (tot > 1) fsm.w += a * (F[0].fz / tot - fsm.w);
  $('w-l').style.width = (fsm.w * 100).toFixed(1) + '%'; $('w-r').style.width = ((1 - fsm.w) * 100).toFixed(1) + '%';
  $('v-w').textContent = tot > 1 ? `left ${Math.round(fsm.w * 100)}% · right ${Math.round((1 - fsm.w) * 100)}% of ${tot.toFixed(1)} N` : 'both feet off the floor';
  for (const f of [0, 1]) {
    const c = $(f ? 'cop-r' : 'cop-l'), share = tot > 1 ? F[f].fz / tot : 0;
    if (isNaN(F[f].x)) { c.setAttribute('r', 0); continue; }
    const s = fsm.cop[f]; s[0] += a * (F[f].x - s[0]); s[1] += a * (F[f].y - s[1]);
    c.setAttribute('cx', ((f ? 155 : 45) + (f ? 1 : -1) * Math.max(-34, Math.min(34, s[1])) * 0.5).toFixed(1));
    c.setAttribute('cy', (44 - Math.max(-72, Math.min(72, s[0])) * 64 / 140).toFixed(1));
    c.setAttribute('r', (2.5 + 5 * share).toFixed(1));
  }
  for (const f of [0, 1]) {                                        // step height: lowest corner of the sole above the floor
    const g = env.sole[f], d = env.data, m = env.model, R = d.geom_xmat.subarray(9 * g, 9 * g + 9);
    let z = 1e9; for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1])
      z = Math.min(z, d.geom_xpos[3 * g + 2] + R[6] * sx * m.geom_size[3 * g] + R[7] * sy * m.geom_size[3 * g + 1] + R[8] * sz * m.geom_size[3 * g + 2]);
    const h = z * 1000;
    const x = d.geom_xpos[3 * g] * 1000, y = d.geom_xpos[3 * g + 1] * 1000, hy = torsoYaw();
    if (h > 3) { if (!fsm.air[f]) { fsm.x0[f] = x; fsm.y0[f] = y; } fsm.air[f] = Math.max(fsm.air[f], h); }
    else if (fsm.air[f] > 0) {                                       // step length along the robot's heading; ignore lifts under 5 mm
      if (fsm.air[f] >= 5) { fsm.step[f] = fsm.air[f]; fsm.len[f] = Math.abs((x - fsm.x0[f]) * Math.cos(hy) + (y - fsm.y0[f]) * Math.sin(hy)); }
      fsm.air[f] = 0;
    }
  }
  const st = f => fsm.step[f] ? `${Math.round(fsm.step[f])} mm high, ${Math.round(fsm.len[f])} mm long` : '–';
  $('v-lift').textContent = `last step: left ${st(0)} · right ${st(1)}`;
  for (const [, j] of LOADS) for (const k of [j, j + 5]) {
    fsm.load[k] += a * (Math.abs(env.data.actuator_force[k]) / TMAX * 100 - fsm.load[k]);
    const el = $('ld-' + k); el.style.width = Math.min(100, fsm.load[k]).toFixed(1) + '%'; el.style.background = fsm.load[k] >= 55 ? 'var(--fall)' : 'var(--act)';
  }
}

// ---------------------------------------------------------------- "what just happened": each event explained from the real numbers
// A push, rope, drag or skill change opens a short window; at its end the caption names the sensor groups that moved most
// (compared with how much they moved just before), the peak tilt and fall chances, and the joints the brain corrected most.
// The same rows light up in the diagram, so the robot's action and the brain's reaction are seen together.
const DIRN = { fwd: 'forward', back: 'backward', left: 'to the left', right: 'to the right' };
const EVG = [[0, 3, 0.01, 'tilt sensor'], [3, 6, 0.025, 'gyro'], [6, 16, 0.01, 'joint angles'], [16, 26, 0.01, 'joint speeds']];   // group = GROUPS index
const jname = i => `${JOINT_NAME[i % 5]} ${i < 5 ? 'L' : 'R'}`;
const pct = x => Math.round(x * 100) + '%';
const EV = { hist: [], cur: null, armF: true, armI: true, fallFirst: null, skill: 1, dragging: false, hideT: 0, alarms: [] };
function evReset() { $('events').innerHTML = '<li class="ev0">What just happened: push, pull or change the skill and each event is explained here. Click a time to replay that moment.</li>'; if (flow) flow.clear(); EV.hist = []; EV.cur = null; EV.alarms = []; EV.armF = EV.armI = true; EV.fallFirst = null; EV.skill = SKILL.stand; EV.dragging = false; }
function tiltDeg() { return (env.tilt || 0) * 180 / Math.PI; }
function evStart(kind, label, ticks) {
  if (!env || !S.t || S.fellAt !== null) return;
  if (EV.cur) evFinish();
  const H = EV.hist.length ? EV.hist : [{ obs: S.t.obs.slice(0, 26), a: Float32Array.from(S.lastA || S.t.action) }];
  const last = H.slice(-5), pre = new Float32Array(26), preA = new Float32Array(10);
  for (const h of last) { for (let i = 0; i < 26; i++) pre[i] += h.obs[i] / last.length; for (let j = 0; j < 10; j++) preA[j] += h.a[j] / last.length; }
  const preRange = EVG.map(([a, b]) => { let r = 0; for (let i = a; i < b; i++) { let lo = 1e9, hi = -1e9; for (const h of H) { lo = Math.min(lo, h.obs[i]); hi = Math.max(hi, h.obs[i]); } r = Math.max(r, hi - lo); } return r; });
  if (flow && kind !== 'skill') flow.ripple();
  EV.cur = { kind, label, t0: S.tick, peakTick: S.tick, n: ticks, pre, preA, preRange, z0: Array.from(S.t.z), tilt: tiltDeg(), fall: S.t.fall, risk: S.im ? S.im.risk : 0, gd: EVG.map(() => 0), jd: new Float32Array(10) };
  evShow(label + ' …', true);
}
function evTick(a) {
  const t = S.t; EV.hist.push({ obs: t.obs.slice(0, 26), a: Float32Array.from(a) }); if (EV.hist.length > 25) EV.hist.shift();
  const sk = env.skill;                                             // skill changes and walk start/end
  if (sk !== EV.skill) {
    const was = EV.skill; EV.skill = sk;
    if (sk === SKILL.walk) { evShow(S.tinyWalk ? 'Walking, with TinyWorld setting the motors itself. Under the real motor limits it falls in most walks.' : 'Walking: the teacher network now sets the motors and TinyWorld keeps forecasting. Watch the gait clock row and the knees.'); flow && flow.mark({ groups: [6, 7], joints: [2, 7] }); }
    else if (was === SKILL.walk && sk === SKILL.stand) evStart('skill', 'The walk ended with both feet down; now standing', 50);
    else evStart('skill', `Now ${SKILL_NAME[sk]}`, 50);
  }
  if (S.drag && !EV.dragging) { EV.dragging = true; evStart('drag', 'You pulled it by hand', 50); } else if (!S.drag) EV.dragging = false;
  const c = EV.cur;
  if (c) {
    if (tiltDeg() > c.tilt) c.peakTick = S.tick; c.tilt = Math.max(c.tilt, tiltDeg()); c.fall = Math.max(c.fall, t.fall); if (S.im) c.risk = Math.max(c.risk, S.im.risk);
    EVG.forEach(([lo, hi], g) => { let d = 0; for (let i = lo; i < hi; i++) d = Math.max(d, Math.abs(t.obs[i] - c.pre[i])); c.gd[g] = Math.max(c.gd[g], d); });
    for (let j = 0; j < 10; j++) c.jd[j] = Math.max(c.jd[j], Math.abs(a[j] - c.preA[j]));
    if (S.tick - c.t0 >= c.n) evFinish();
  }
  const tl = tiltDeg();                                             // the two alarms, with a little hysteresis
  const pend = n => EV.alarms.some(x => x.name === n);              // one caption per alarm episode
  if (t.fall > 0.5 && EV.armF) { EV.armF = false; if (EV.fallFirst === null) EV.fallFirst = S.tick; if (!pend('fall-head')) { evShow(`Fall head passed 50% at ${tl.toFixed(1)}° of tilt: TinyWorld rates a fall in the next 0.5 s as likely.`); EV.alarms.push({ tick: S.tick, name: 'fall-head' }); } flow && flow.mark({ stages: ['fall'] }); }
  else if (t.fall < 0.3) { EV.armF = true; EV.fallFirst = null; }   // the alarm episode is over
  if (S.im && S.im.risk > 0.5 && EV.armI) { EV.armI = false; if (!pend('imagination')) { evShow(`Imagined risk passed 50% at ${tl.toFixed(1)}° of tilt: its half-second look-ahead now ends in a fall.`); EV.alarms.push({ tick: S.tick, name: 'imagination' }); } flow && flow.mark({ stages: ['imag', 'risk'] }); }
  else if (S.im && S.im.risk < 0.3) EV.armI = true;
  while (EV.alarms.length && S.tick - EV.alarms[0].tick >= 50) {     // an alarm with no fall 1 s later is reported as a false alarm
    const al = EV.alarms.shift();
    evShow(`No fall followed the ${al.name} alarm at ${(al.tick * 0.02).toFixed(1)} s: a false alarm. The alarms rank danger; they are not calibrated chances.`, false, false, al.tick);
  }
}
function evFinish() {
  const c = EV.cur; EV.cur = null; if (!c) return;
  const gs = EVG.map((g, k) => [k, c.gd[k] / (c.preRange[k] + g[2])]).filter(x => x[1] > 2).sort((x, y) => y[1] - x[1]).slice(0, 2).map(x => x[0]);
  const js = [...c.jd.keys()].filter(j => c.jd[j] > 0.08).sort((x, y) => c.jd[y] - c.jd[x]).slice(0, 2);
  const gtxt = gs.length ? gs.map(k => EVG[k][3]).join(' and ') + ' changed most' : 'the sensors barely changed';
  const jtxt = js.length ? `commands that changed most: ${js.map(jname).join(', ')}` : 'its commands barely changed';
  const zc = S.t ? S.t.z.reduce((n, v, g) => n + (v !== c.z0[g] ? 1 : 0), 0) : 0;
  let txt;
  if (c.kind === 'skill') txt = `${c.label}: the skill input changed → ${zc} of 16 latent slots changed → ${jtxt}. Tilt stayed under ${Math.max(1, Math.ceil(c.tilt))}°.`;
  else txt = `${c.label} → ${gtxt} → tilt peaked at ${c.tilt.toFixed(1)}°, fall head at ${pct(c.fall)}${c.risk >= 0.2 ? `, imagined risk at ${pct(c.risk)}` : ''} → ${jtxt}.`;
  evShow(txt, false, false, c.peakTick);
  if (flow) flow.mark({ groups: c.kind === 'skill' ? [6] : gs, joints: js, stages: c.fall >= 0.3 ? ['fall'] : [] });
}
function evShow(text, pending, fell, key = S.tick) {
  const cap = $('evcap'); if (S.fellAt !== null && !fell) { evLog(text, key); return; }
  cap.textContent = text; cap.classList.add('on'); cap.classList.toggle('pend', !!pending); cap.classList.toggle('fell', !!fell); $('hint').style.display = 'none';
  clearTimeout(EV.hideT); if (!fell) EV.hideT = setTimeout(() => cap.classList.remove('on'), pending ? 9000 : 7000);
  if (!pending) evLog(text, key);
}
function evLog(text, key = S.tick) {
  const ol = $('events'), li = document.createElement('li'), b = document.createElement('button'), sp = document.createElement('span');
  b.className = 'evt'; b.textContent = (S.tick * 0.02).toFixed(1) + ' s'; b.title = 'Replay this moment'; sp.textContent = text; sp.title = text; li.append(b, sp);
  const clip = REC.buf.slice(); let ki = clip.length - 1; if (clip.length && key >= clip[0].tick) while (ki > 0 && clip[ki].tick > key) ki--;
  li._clip = clip; li._k = ki; if (clip.length) b.textContent = (clip[ki].tick * 0.02).toFixed(1) + ' s';
  ol.querySelector('.ev0')?.remove(); ol.prepend(li); while (ol.children.length > 4) ol.lastChild.remove();
}

// ---------------------------------------------------------------- replay a moment: the last 2.5 s of poses and brain states
// The robot is not rewound in physics: the page redraws the recorded pose and the recorded TinyWorld state, frozen, with a
// slider through the clip. "Back to live" (or any control) returns to the simulation where it really is.
const REC = { buf: [] };
function recFrame() {
  const d = env.data; REC.buf.push({ tick: S.tick, t: S.t, im: S.im, tilt: tiltDeg(), force: force(), push: S.pushVis && S.tick < S.pushVis.until ? S.pushVis.v : null, pose: { xpos: d.xpos.slice(), xmat: d.xmat.slice(), xipos: d.xipos.slice() } });
  if (REC.buf.length > 125) REC.buf.shift();
}
function syncPause() { const b = $('pause'); b.setAttribute('aria-pressed', S.paused ? 'true' : 'false'); b.textContent = S.paused ? 'Resume' : 'Pause'; }
function inspect(clip, k) {
  if (!clip || !clip.length || !flow) return;
  if (!S.inspect) { S.inspect = { wasPaused: S.paused }; flow.hold(); }
  S.inspect.clip = clip; S.inspect.i = Math.max(0, Math.min(clip.length - 1, k)); S.paused = true; syncPause(); $('evcap').classList.remove('on');
  const r = $('insp-r'); r.max = clip.length - 1; r.value = S.inspect.i; $('insp').hidden = false; showInspect();
}
function showInspect() {
  const I = S.inspect, f = I.clip[I.i], mh = [];
  for (let j = 0; j <= I.i; j++) { const t = I.clip[j].t; let d = 0; for (let q = 0; q < t.deter.length; q++) d += Math.abs(t.deter[q] - t.deterPrev[q]); mh.push([I.clip[j].tick * 0.02, d / t.deter.length]); }
  flow.update(f.t, f.im, 1e-3, { force: f.force, push: f.push, exact: true, snap: true, mh: mh.filter(p => p[0] > f.tick * 0.02 - 2), tnow: f.tick * 0.02 });
  $('insp-t').textContent = `Replay of ${(f.tick * 0.02).toFixed(2)} s`;
  $('insp-v').textContent = `tilt ${f.tilt.toFixed(1)}° · fall head ${pct(f.t.fall)} · imagined risk ${f.im ? pct(f.im.risk) : '–'} · colours show exact values`;
}
function endInspect() {
  if (!S.inspect) return; S.paused = S.inspect.wasPaused; S.inspect = null; $('insp').hidden = true; syncPause();
  if (flow) { flow.release(); if (S.t) flow.update(S.t, S.im, 1e-3, { force: force() }); }
  if (S.fellAt !== null) $('evcap').classList.add('on');             // the fall caption has no timer: bring it back
}
$('events').addEventListener('click', e => { const li = e.target.closest('li'); if (li && li._clip) inspect(li._clip, li._k); });
$('insp-r').addEventListener('input', e => { if (S.inspect) { S.inspect.i = +e.target.value; showInspect(); } });
$('insp-x').addEventListener('click', endInspect);

// ---------------------------------------------------------------- loading
const TEACH = (new URLSearchParams(location.search).get('teacher') || 'teacher_v41s').replace(/[^\w-]/g, '');   // walking teacher file (?teacher=)
const getJ = p => fetch(p).then(r => { if (!r.ok) throw new Error(p); return r.json(); });
const [weights, teacher, servo, settings, meshIdx, realData, xml] = await Promise.all([
  getJ('data/weights.json'), getJ(`data/sim/${TEACH}.json`), getJ('data/sim/servo_model.json'), getJ('data/sim/settings.json'),
  getJ('data/sim/robot_meshes.json'), getJ('data/real_e19.json'), fetch('data/sim/robot.xml').then(r => r.text())]);
settings.STEP_T_WALK = +new URLSearchParams(location.search).get('steptime') || settings.STEP_T_WALK;   // seconds per step while walking (?steptime=2.5)
const WALK_SPEED = +new URLSearchParams(location.search).get('speed') || settings.WALK_SPEED || 1;   // x the teacher's nominal walking speed (?speed=0.3: half-length steps)
const HEADING_K = 1.0;                                            // heading hold gain (rad/s per rad of heading error)
{
  const sel = $('walkstyle'), cur = `${TEACH}|${settings.STEP_T_WALK}`;
  if (![...sel.options].some(o => o.value === cur)) sel.add(new Option(`${TEACH}, ${settings.STEP_T_WALK} s steps`, cur));
  sel.value = cur;
  sel.addEventListener('change', e => {
    const [t, st] = e.target.value.split('|'), u = new URLSearchParams(location.search);
    u.set('teacher', t); u.set('steptime', st); u.delete('speed'); u.delete('lift'); location.search = u.toString();
  });
}
const LIFT_MM = +new URLSearchParams(location.search).get('lift') || (TEACH === 'teacher_v41s' && settings.LIFT_MM) || Math.round(teacher.params.lift_slow * 1000);
teacher.params.lift_slow = LIFT_MM / 1000;                       // scripted swing height of the walk (page address ?lift=10 to try others)
const meshBin = (() => { const s = atob(meshIdx.b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return u.buffer; })();
wm = new TinyWorld(weights);
real = new RealReplay($('p-real'), realData);
flow = new Flow($('p-flow'), wm, link, tip);
const retheme = () => { if (view) view.applyTheme(); flow.retheme(); real.retheme(); };
new MutationObserver(retheme).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', retheme);

let mj = null;
try { mj = await loadMujoco(); }
catch (err) { fallback('This browser could not start the physics engine (WebAssembly). The model flow replays a recorded run instead; the real-robot replay works as normal.'); }

if (mj) {
  env = new SharangSim.SimEnv(mj, { xml, teacher, servo, settings });
  const names = []; for (const n of BODIES) { const id = mj.mj_name2id(env.model, mj.mjtObj.mjOBJ_BODY.value, n); if (id >= 0) names[id] = n; }
  view = new RobotView($('c3d'), meshIdx, meshBin, names, {
    onHover: (l, e) => {
      link.set(l);
      if (l && e) { tip.innerHTML = `<b>${JOINT_NAME[l.i % 5]} ${l.i < 5 ? 'L' : 'R'}</b> · command ${S.t ? S.t.action[l.i].toFixed(2) : '–'}`; tip.style.display = 'block'; tip.style.left = e.clientX + 14 + 'px'; tip.style.top = e.clientY - 34 + 'px'; }
      else tip.style.display = 'none';
    },
    onRope: (f, p) => { S.drag = f; S.handle = p || null; },
    onRopeStart: () => endInspect()
  });
  env.setCommand(SKILL.stand, 0, 0, settings.STEP_T_WALK);
  o = env.reset(0); wm.reset();
  feetSetup();
  $('loading').remove();
  window.__tw = { env, wm, S };                                           // for the page's own checks
  requestAnimationFrame(frame);
}

function force() {
  if (S.drag) return S.drag;
  return S.ropeSlider > 0 ? [-S.ropeSlider, 0] : [0, 0];                // slider: a rope from behind, as in training
}
function tick() {
  const stood = env.skill === SKILL.stand && S.pendingSkill === null ? (S.tick - S.standSince) * 0.02 : -1;
  if (S.wantWalk && stood >= env.s.WALK_STAND_S) startWalk();
  if (S.afterStand !== null && stood >= env.s.WALK_END_STAND_S) { env.setCommand(S.afterStand, 0, 0, settings.STEP_T_WALK); S.afterStand = null; }
  const t = wm.step(o, S.first); S.first = false;
  const teacherWalks = env.skill === SKILL.walk && !S.tinyWalk;
  let a = teacherWalks ? env.teacherAction(o) : t.action;
  if (env.skill === SKILL.walk && S.ready > 0) {                    // get ready: scripted walking crouch only (no learned correction), clock moved
    const k = S.readyN - S.ready;                                    // slowly to the step start, so the knees bend and the weight shifts with both feet down
    env.P.phase = (READY_PH0 + (env.s.WALK_PHASE0 - READY_PH0) * k / S.readyN - 0.02 * env.P.gaitHz + 1) % 1; a = ZERO10; S.ready--;
  } else if (env.skill !== SKILL.walk) S.ready = 0;
  env.ext = force();
  if (teacherWalks && !(S.ready > 0) && S.yaw0 !== undefined) {   // heading hold: the walking models drift a few deg/s when told to go straight;
    const e = Math.atan2(Math.sin(torsoYaw() - S.yaw0), Math.cos(torsoYaw() - S.yaw0)), wmax = 0.4 * env.P.vNom / 0.13;   // steer back with a
    env.w = Math.max(-wmax, Math.min(wmax, -HEADING_K * e));     // small turn command, within the range the models were trained on
  }
  env.P.tiltTrain = teacherWalks;                 // the teacher's own tilt convention (robot.js base); E19 keeps demo/policy.py's
  o = env.step(a, S.push); S.push = null;
  S.tick++; S.t = t; S.teacher = teacherWalks; S.lastA = a;
  if (S.tick % 5 === 0 || !S.im) S.im = wm.imagine(25);                // the chip renews the 0.5 s forecast every 0.1 s
  recFrame(); evTick(a);                                             // record first, so an event's clip holds its own tick
  if (S.pendingSkill !== null && env.P.inDoubleSupport()) {
    env.setCommand(SKILL.stand, 0, 0, settings.STEP_T_WALK); S.standSince = S.tick;
    S.afterStand = S.pendingSkill !== SKILL.stand ? S.pendingSkill : null; S.pendingSkill = null;
  }
  if (env.fell && S.fellAt === null) {
    if (EV.cur) evFinish();
    S.fellAt = S.tick; EV.alarms = [];
    evShow(`It fell (tilt ${tiltDeg().toFixed(0)}°).` + (EV.fallFirst !== null ? ` The fall head had passed 50% ${((S.tick - EV.fallFirst) * 0.02).toFixed(2)} s earlier.` : ' The fall head had not passed 50% before it.') + ' Press Reset.', false, true, EV.fallFirst !== null ? EV.fallFirst : S.tick);
  }
}
let acc = 0, last = performance.now(), fc = 0;
function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  if (S.inspect) {                                                   // replay: recorded pose and state, frozen
    const f = S.inspect.clip[S.inspect.i];
    view.update(f.pose, { force: f.force, handle: null }); view.render(); flow.setAnim(false, S.speed);
    $('badge').innerHTML = `<b>Replay</b> of ${(f.tick * 0.02).toFixed(2)} s, frozen<br><span style="color:var(--sub)">drag the slider above the diagram · Back to live returns</span>`;
    $('m-tilt').style.width = Math.min(100, f.tilt / 45 * 100) + '%'; $('v-tilt').textContent = f.tilt.toFixed(1) + '°';
    $('m-fall').style.width = f.t.fall * 100 + '%'; $('v-fall').textContent = pct(f.t.fall);
    const rk = f.im ? f.im.risk : 0; $('m-imag').style.width = rk * 100 + '%'; $('v-imag').textContent = pct(rk);
    requestAnimationFrame(frame); return;
  }
  const stopped = S.paused || S.fellAt !== null;              // like the trainer: the episode ends at the fall
  if (!stopped) { acc += dt * S.speed; let n = 0; while (acc >= 0.02 && n < 4) { tick(); acc -= 0.02; n++; } if (n === 4) acc = 0; }
  const f = force();
  view.update(env.data, { force: f, handle: S.drag ? S.handle : null });
  view.render();
  hud(f);
  feetHud();
  flow.setAnim(!stopped, S.speed);
  if (++fc % 3 === 0 && S.t) {
    flow.update(S.t, S.im, (S.tick - S.lastFlowTick) * 0.02 || 1e-3, { force: f, push: S.pushVis && S.tick < S.pushVis.until ? S.pushVis.v : null });
    S.lastFlowTick = S.tick;
  }
  requestAnimationFrame(frame);
}
function hud(f) {
  const sk = env.skill, who = S.teacher ? '<b>Teacher V41S</b> walks; TinyWorld forecasts' : `<b>TinyWorld E19</b> is in control: ${SKILL_NAME[sk]}`;
  $('badge').innerHTML = `${who}<br><span style="color:var(--sub)">${(S.tick * 0.02).toFixed(1)} s · ${S.pendingSkill !== null ? 'stopping when both feet are down…' : S.afterStand !== null ? `walk ended; standing ${Math.max(0, env.s.WALK_END_STAND_S - (S.tick - S.standSince) * 0.02).toFixed(1)} s, then ${SKILL_NAME[S.afterStand]}` : S.ready > 0 ? `getting ready: bending the knees and shifting the weight, both feet down (${(S.ready * 0.02).toFixed(1)} s)` : S.wantWalk ? `standing still ${Math.max(0, env.s.WALK_STAND_S - (S.tick - S.standSince) * 0.02).toFixed(1)} s more before walking, as on the robot` : env.gapWarn ? 'feet close together' : 'simulation, real weights'}</span>`;
  $('badge').style.borderLeftColor = S.teacher ? 'var(--sens)' : 'var(--act)';
  const dts = (S.tick - S.lastHudTick) * 0.02 || 0.02, al = 1 - Math.exp(-dts / 0.12), hm = S.hm; S.lastHudTick = S.tick;   // meters: ~0.1 s of robot time
  hm.tilt += al * ((env.tilt || 0) * 180 / Math.PI - hm.tilt); hm.fall += al * ((S.t ? S.t.fall : 0) - hm.fall); hm.risk += al * ((S.im ? S.im.risk : 0) - hm.risk);
  const tilt = hm.tilt, fall = hm.fall, risk = hm.risk;
  $('m-tilt').style.width = Math.min(100, tilt / 45 * 100) + '%'; $('v-tilt').textContent = tilt.toFixed(1) + '°';
  $('m-fall').style.width = fall * 100 + '%'; $('v-fall').textContent = Math.round(fall * 100) + '%';
  $('m-imag').style.width = risk * 100 + '%'; $('v-imag').textContent = Math.round(risk * 100) + '%';
  const N = Math.hypot(f[0], f[1]), lab = $('ropelab');
  if (N > 0.05 && view.handleP) { const [x, y, vis] = view.project(view.handleP); lab.style.display = vis ? 'block' : 'none'; lab.style.left = x + 8 + 'px'; lab.style.top = y - 24 + 'px'; lab.textContent = `rope ${N.toFixed(1)} N`; }
  else lab.style.display = 'none';
}
async function fallback(msg) {
  $('loading').textContent = msg;
  const ro = await getJ('data/rollout.json'); let i = 0;
  setInterval(() => { const t = wm.step(ro.obs[i], ro.first[i]); const im = wm.imagine(25); flow.update(t, im); i = (i + 1) % ro.obs.length; if (i === 0) wm.reset(); }, 80);
}
