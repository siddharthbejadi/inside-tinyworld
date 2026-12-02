// SHARANG in the browser: a line-by-line port of the control loop E19 was trained and gated in
// (legs_v2/onboard/brain/scurve.py, legs_v2/skills/bezier_gait.py, legs_v2/demo/policy.py and
// mixed_training/r2dreamer/envs/legs_v2_teacher.py in evaluation mode), running on MuJoCo (WASM) physics.
(function (root) {
  'use strict';
  const PI = Math.PI, rad = d => d * PI / 180;
  const clip = (x, a, b) => Math.min(b, Math.max(a, x));
  const DT = 0.02;

  // ---------------------------------------------------------------- S-curve (jerk-limited follower), = scurve.py
  class SCurve {
    constructor(vmax, amax, jmax, x = 0) { this.vmax = vmax; this.amax = amax; this.jmax = jmax; this.x = x; this.v = 0; this.a = 0; }
    step(target, dt) {
      const e = target - this.x, sgn = e >= 0 ? 1 : -1, a = this.amax, j = this.jmax, d = Math.abs(e);
      const vBig = 0.5 * (-a * a / j + Math.sqrt(a ** 4 / (j * j) + 8 * a * d));
      const vStop = vBig >= a * a / j ? vBig : (d * Math.sqrt(j)) ** (2 / 3);
      const vDes = sgn * Math.min(this.vmax, 0.80 * vStop);
      const aDes = Math.max(-this.amax, Math.min(this.amax, (vDes - this.v) / Math.max(1.5 * dt, 0.08)));
      const da = Math.max(-this.jmax * dt, Math.min(this.jmax * dt, aDes - this.a));
      this.a += da; this.v += this.a * dt; this.x += this.v * dt;
      if (Math.abs(target - this.x) < 1e-4 && Math.abs(this.v) < 2e-3) { this.x = target; this.v = 0; this.a = 0; }
      return this.x;
    }
  }

  // ---------------------------------------------------------------- Bezier foot path + exact leg IK, = bezier_gait.py
  const L1 = 0.090, L2 = 0.090;
  const minjerk = u => { u = clip(u, 0, 1); return u ** 3 * (10 - 15 * u + 6 * u * u); };
  const bell = u => { u = clip(u, 0, 1); return 64 * u ** 3 * (1 - u) ** 3; };
  function legIK(x, z) {
    const r2 = x * x + z * z, c = clip((r2 - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1, 1), knee = Math.acos(c);
    const psi = Math.atan2(-x, -z), hip = psi - Math.atan2(L2 * Math.sin(knee), L1 + L2 * Math.cos(knee));
    return [hip, knee, -(hip + knee)];
  }
  function footPath(u, swinging, stride, height, z0, swingFrac = 0.8) {
    const a = (1 - swingFrac) / 2, us = clip((u - a) / swingFrac, 0, 1), tSt = swinging ? 0 : u;
    const x = swinging ? -stride / 2 + stride * minjerk(us) : stride / 2 - stride * tSt;
    return [x, z0 + (swinging ? height * bell(us) : 0)];
  }

  // ---------------------------------------------------------------- the skills policy, = demo/policy.py
  const REF = { A_roll: 0.0841, lift: 0.55, stride: 0.1792, d_lift: 0.0931, d_stride: 0.2867, k0: 0.4, lean: 0.0062, rga: 0.9068,
    sign: -1, v: 0.16, kp_pitch: -0.5386, kd_pitch: -0.0029, kp_roll: 1.1577, kd_roll: -0.0109 };
  const ONE = { lift: 0.45, gain: 1.12, kp_roll: 0.6, kd_roll: 0.02 };
  const SKILL = { walk: 0, stand: 1, sit: 2, one_leg_left: 3, one_leg_right: 4 };

  function b64f32(s) {
    const bin = typeof atob === 'function' ? atob(s) : Buffer.from(s, 'base64').toString('binary');
    const u8 = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return new Float32Array(u8.buffer);
  }

  class Policy {
    constructor(teacher, lo, hi, torso, settings) {
      const p = teacher.params; this.p = p;
      this.W = {}; for (const k in teacher.arrays) this.W[k] = { s: teacher.arrays[k].shape, v: b64f32(teacher.arrays[k].b64) };
      this.lo = lo; this.hi = hi; this.torso = torso; this.SIT_KNEE = settings.SIT_KNEE;
      this.q0 = Float64Array.from(p.q_def); this.res = p.residual; this.th = p.one_th || 0; this.ampRate = Float64Array.from(p.amp_rate);
      this.turnK = p.turn_k || 0; this.strideMult = p.stride_mult ?? 1; this.toe = p.toe || 0;
      this.jlim = [p.joint_vmax, p.joint_amax, p.joint_jmax];
      this.hiprollLock = (p.walk_hiproll_lock || 0) > 0; this.anklerollLock = (p.walk_hiproll_lock || 0) > 1.5;
      this.rollBaseScale = p.roll_base_scale ?? 1; this.rollResScale = p.roll_res_scale ?? 1; this.rollMax = p.roll_max_rad || 0;
      this.liftFadeV = p.lift_fade_v || 0;
      this.bez = { beta: p.bezier_beta, z0: p.bez_z0, swing: p.bez_swing, lift: p.bez_lift, turn: p.bez_turn || 0, feetW: p.feet_w ?? 0.092 };
      this.sl = { tmin: p.step_t_min, tmax: p.step_t_max, tnom: p.step_t_nom, liftSlow: p.lift_slow, strideNom: p.stride_nom,
        swayGain: p.sway_gain, swingHi: p.swing_hi, swingDrop: p.swing_drop, swingCap: p.swing_cap_s ?? 99 };
      this.setStepTime(this.sl.tnom);
      this.reset();
    }
    gaitT(T) {
      const s = this.sl, x = clip((T - 0.56) / 3.44, 0, 1), hz = 0.5 / T, sw = Math.min(s.swingHi - s.swingDrop * x, s.swingCap / T);
      return [hz, sw, REF.A_roll * (1 + s.swayGain * x), s.strideNom * hz / (1 - sw / 2)];
    }
    setStepTime(T) { this.T = clip(T, this.sl.tmin, this.sl.tmax); [this.gaitHz, this.swing, this.swayA, this.vNom] = this.gaitT(this.T); return this.vNom; }
    reset() { this.jf = null; this.prevA = new Float64Array(10); this.phase = 0; this.amp = new Float64Array(5); }
    inDoubleSupport() {                                          // = Policy.in_double_support: both feet meant to be down
      const th = ((2 * PI * this.phase - REF.d_lift) % (2 * PI) + 2 * PI) % (2 * PI), u = (th % PI) / PI, a = (1 - this.swing) / 2;
      return u < a || u > 1 - a;
    }
    base(d, vx, wcmd) {
      const t = this.torso * 9, R = d.xmat, w0 = d.qvel[3], w1 = d.qvel[4];
      // Torso pitch/roll for the scripted balance feedback. The walking teachers (skills_mjx_v27 and later: V41S, v43-v50) were
      // trained reading them from the gravity vector, pitch = atan2(R20, R22), roll = atan2(-R21, R22): the OPPOSITE sign of the
      // matrix form below that demo/policy.py, the CPU training copy and the firmware use (and that E19 was trained with).
      // tiltTrain (set by the app while a teacher walks) selects the training form. Found 2026-12-02: with the matrix form v50
      // fell 19/19 at 1.5 s steps here, with the training form 0/19 (training physics: 4/64).
      const pitch = this.tiltTrain ? Math.atan2(R[t + 6], R[t + 8]) : Math.atan2(R[t + 2], R[t + 8]);
      const roll = this.tiltTrain ? Math.atan2(-R[t + 7], R[t + 8]) : Math.atan2(-R[t + 5], R[t + 8]);
      const amp = this.amp, q0 = this.q0, ph = 2 * PI * this.phase;
      const sway = REF.sign * this.swayA * Math.sin(ph) * this.rollBaseScale;
      const fbR = (REF.kp_roll * roll + REF.kd_roll * w0) * this.rollBaseScale;
      let rHip, rAnk;
      if (this.rollMax > 0) { rHip = clip(sway + fbR, -this.rollMax, this.rollMax); rAnk = clip(-sway * REF.rga, -this.rollMax, this.rollMax); }
      else { rHip = sway + fbR; rAnk = -sway * REF.rga; }
      const fbP = REF.kp_pitch * pitch + REF.kd_pitch * w1, sL = Math.sin(ph - REF.d_lift);
      const scale = clip(vx / (REF.v * this.strideMult), -0.5, 1.3);
      let gait = [];
      for (const [sgn, lift, side] of [[-1, REF.lift * Math.max(0, -sL) ** 2, 1], [1, REF.lift * Math.max(0, sL) ** 2, -1]]) {
        const st = scale + side * this.turnK * clip(wcmd, -0.6, 0.6);
        const hip = -REF.k0 / 2 + REF.lean + sgn * REF.stride * this.strideMult * st * Math.cos(ph - REF.d_stride) - lift;
        const knee = REF.k0 + 2 * lift, toe = this.toe * Math.min(Math.abs(scale), 1) * (-sgn * Math.cos(ph - REF.d_stride));
        gait.push(rHip, hip, knee, -(hip - REF.lean + knee) + fbP - toe, rAnk);
      }
      if (this.bez.beta > 0) {
        const swing = this.swing, liftH = this.sl.liftSlow, stride = vx * (1 - swing / 2) / this.gaitHz;
        const th = ((2 * PI * this.phase - REF.d_lift) % (2 * PI) + 2 * PI) % (2 * PI), bz = [];
        for (const left of [true, false]) {
          const sw = left ? th >= PI : th < PI;
          const u = sw ? (left ? (th - PI) / PI : th / PI) : (left ? th / PI : (th - PI) / PI);
          const stLeg = stride + (left ? -1 : 1) * this.bez.turn * 0.5 * this.bez.feetW / this.gaitHz * clip(wcmd, -0.6, 0.6);
          const h = this.liftFadeV > 0 ? liftH * Math.min(1, Math.abs(vx) / this.liftFadeV) : (Math.abs(vx) > 0.01 ? liftH : 0);
          const [fx, fz] = footPath(u, sw, stLeg, h, this.bez.z0, swing), [hp, kn, an] = legIK(fx, fz);
          bz.push(this.hiprollLock ? 0 : rHip, hp + REF.lean, kn, an + fbP, this.anklerollLock ? 0 : rAnk);
        }
        const b = this.bez.beta; gait = gait.map((g, i) => (1 - b) * g + b * bz[i]);
      }
      const S = this.SIT_KNEE, sitp = [0, -S / 2, S, -S / 2, 0, 0, -S / 2, S, -S / 2, 0];
      const out = new Float64Array(10);
      for (let i = 0; i < 10; i++) out[i] = q0[i] + amp[0] * (gait[i] - q0[i]) + amp[2] * (sitp[i] - q0[i]);
      for (const [k, side] of [[3, 1], [4, -1]]) {
        const sh = amp[k], lf = clip((sh - 0.6) / 0.4, 0, 1);
        const r_ = REF.sign * side * this.th * ONE.gain * sh + (ONE.kp_roll * roll + ONE.kd_roll * w0) * sh;
        const dl = [r_, 0, 0, 0, -r_, r_, 0, 0, 0, -r_], free = [0, -1, 2, -1, 0].map(v => v * ONE.lift * lf);
        for (let i = 0; i < 5; i++) { if (side > 0) dl[5 + i] += free[i]; else dl[i] += free[i]; }
        for (let i = 0; i < 10; i++) out[i] += dl[i];
      }
      return out;
    }
    obs(d, skill, vx, w) {
      const t = this.torso * 9, R = d.xmat, o = new Float64Array(66);
      o[0] = -R[t + 6]; o[1] = -R[t + 7]; o[2] = -R[t + 8];                       // g = R^T (0, 0, -1)
      for (let i = 0; i < 3; i++) o[3 + i] = d.qvel[3 + i] * 0.25;
      for (let i = 0; i < 10; i++) { o[6 + i] = d.qpos[7 + i] - this.q0[i]; o[16 + i] = d.qvel[6 + i] * 0.05; o[26 + i] = this.prevA[i]; }
      o[36] = vx * 5; o[37] = w * 1.5; o[38 + skill] = 1;
      o[43] = Math.sin(2 * PI * this.phase); o[44] = Math.cos(2 * PI * this.phase);
      for (let i = 0; i < 10; i++) { o[45 + i] = this.jf ? this.jf[i].v * 0.25 : 0; o[55 + i] = this.jf ? this.jf[i].a * 0.02 : 0; }
      o[65] = (this.T - this.sl.tnom) / 1.25;
      return o;
    }
    // teacher MLP 68 -> 256 -> 256 -> 10 (tanh, clip): o (66) + privileged rope force in the body frame / 8 N
    teacher(o66, priv) {
      const x = new Float64Array(68); x.set(o66); x[66] = priv[0]; x[67] = priv[1];
      const dense = (inp, k, n, out, act) => {
        const W = this.W[k + '.w'].v, B = this.W[k + '.b'].v, m = inp.length, y = new Float64Array(n);
        for (let j = 0; j < n; j++) { let s = B[j]; for (let i = 0; i < m; i++) s += inp[i] * W[i * n + j]; y[j] = act(s); }
        return y;
      };
      const h1 = dense(x, 'pi0', 256, null, Math.tanh), h2 = dense(h1, 'pi2', 256, null, Math.tanh);
      return dense(h2, 'act', 10, null, v => clip(v, -1, 1));
    }
  }

  // ---------------------------------------------------------------- the environment, = legs_v2_teacher.py (evaluation mode)
  class SimEnv {
    constructor(mj, assets) {
      const s = assets.settings; this.mj = mj; this.s = s;
      const m = this.model = mj.MjModel.from_xml_string(assets.xml);
      m.opt.timestep = s.DT_PHYS;
      const jid = n => mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT.value, n), bid = n => mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY.value, n);
      for (const n of ['knee_L', 'knee_R']) m.jnt_range[2 * jid(n) + 1] = rad(s.KNEE_MAX_DEG + 2);
      for (let i = 0; i < m.actuator_forcerange.length; i++) m.actuator_forcerange[i] *= s.TORQUE_CAP;
      const d = this.data = new mj.MjData(m);
      const lo = new Float64Array(10), hi = new Float64Array(10);
      for (let a = 0; a < 10; a++) { const j = m.actuator_trnid[2 * a]; lo[a] = m.jnt_range[2 * j] + rad(2); hi[a] = m.jnt_range[2 * j + 1] - rad(2); }
      hi[2] = Math.min(hi[2], rad(s.KNEE_MAX_DEG)); hi[7] = Math.min(hi[7], rad(s.KNEE_MAX_DEG));
      this.torso = bid('torso');
      const P = this.P = new Policy(assets.teacher, lo, hi, this.torso, s);
      const tp = assets.teacher.params;
      this.resGate = tp.res_gate || 0;
      this.gateC = this.resGate ? [tp.gate_walk, tp.gate_other, tp.gate_gain] : null;
      this.seg = ['thigh', 'shank', 'ankle'].map(n => [bid(n + '_L'), bid(n + '_R')]);
      this.foot = [bid('foot_L'), bid('foot_R')];
      this.sole = ['L', 'R'].map(n => mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM.value, 'sole_' + n));
      this.colGapSeg = tp.col_gap_seg ?? 0.057; this.colGapFoot = tp.col_gap_foot ?? 0.074;
      // default crouch, soles on the floor (= Env.__init__)
      const q = Float64Array.from(m.qpos0);
      for (const leg of [0, 5]) { q[8 + leg] = -s.Q_DEF_KNEE / 2; q[9 + leg] = s.Q_DEF_KNEE; q[10 + leg] = -s.Q_DEF_KNEE / 2; }
      d.qpos.set(q); mj.mj_kinematics(m, d);
      q[2] -= Math.min(...this.sole.map(g => d.geom_xpos[3 * g + 2] - m.geom_size[3 * g + 2]));
      this.q0 = q;
      for (let i = 0; i < 10; i++) if (Math.abs(q[7 + i] - P.q0[i]) > 1e-5) throw new Error('default pose differs from the teacher q_def');
      // fitted servo model, nominal values (no randomisation in evaluation mode)
      const grp = ['hip_roll', 'hip_pitch', 'knee', 'ankle_pitch', 'ankle_roll'], sm = assets.servo;
      const pick = f => Float64Array.from([...grp, ...grp].map(g => +sm[g][f]));
      this.sm = { d: pick('d_ticks').map(v => clip(v - 1, 0, 15)), tau: pick('tau_s'), vmax: pick('vmax_rad_s'), b: pick('deadband_deg').map(rad) };
      this.skill = SKILL.stand; this.vx = 0; this.w = 0; this.ext = [0, 0]; this.priv = [0, 0];
      this.reset();
    }
    setCommand(skill, vx, w, T) { this.skill = skill; this.vx = vx; this.w = w; if (T) this.P.setStepTime(T); }
    reset(phase = 0) {
      const mj = this.mj, m = this.model, d = this.data, P = this.P;
      mj.mj_resetData(m, d); d.qpos.set(this.q0); mj.mj_forward(m, d);
      const ql = Array.from(d.qpos.subarray(7, 17));
      this.prevTgt = Float64Array.from(ql); this.smX = Float64Array.from(ql); this.smV = new Float64Array(10); this.smHist = [Float64Array.from(ql)];
      P.reset(); P.jf = ql.map(v => new SCurve(...P.jlim, v)); P.phase = phase;
      this.t = 0; this.fell = false; this.gapWarn = false; this.priv = [0, 0];
      return this.observe();
    }
    observe() {                                                  // Policy.act advances the clock before reading the obs
      const P = this.P; P.phase = (P.phase + DT * P.gaitHz) % 1;
      return P.obs(this.data, this.skill, this.vx, this.w);
    }
    target(a) {                                                  // = _target (evaluation: no one-tick delay)
      const P = this.P, d = this.data, sk = this.skill;
      P.prevA = Float64Array.from(a);
      for (let k = 0; k < 5; k++) P.amp[k] += P.ampRate[k] * ((k === sk ? 1 : 0) - P.amp[k]);
      let gate = 0, gain = 0;
      if (this.resGate) {
        const [t0, dt_, w0, dw] = sk === 0 ? this.gateC[0] : this.gateC[1]; gain = this.gateC[2];
        const gz = -d.xmat[this.torso * 9 + 8], tilt = Math.acos(clip(-gz, -1, 1)), wxy = Math.hypot(d.qvel[3], d.qvel[4]);
        gate = clip(Math.max((tilt - t0) / dt_, (wxy - w0) / dw), 0, 1);
      }
      a = Float64Array.from(a);
      if (sk === SKILL.stand) for (const j of [0, 4, 5, 9]) a[j] *= gate;
      else if (sk === SKILL.walk && P.rollResScale < 1) for (const j of [0, 4, 5, 9]) a[j] *= P.rollResScale;
      const base = P.base(d, this.vx, this.w), q = new Float64Array(10);
      for (let i = 0; i < 10; i++) q[i] = clip(base[i] + P.res * (1 + gain * gate) * a[i], P.lo[i], P.hi[i]);
      if ((sk === SKILL.walk || sk === SKILL.stand) && P.rollMax > 0) for (const j of [0, 4, 5, 9]) q[j] = clip(q[j], P.q0[j] - P.rollMax, P.q0[j] + P.rollMax);
      this.prevTgt = q;
      let out = Array.from(q, (v, i) => clip(P.jf[i].step(v, DT), P.lo[i], P.hi[i]));
      const h = this.smHist; h.push(Float64Array.from(out)); if (h.length > 16) h.splice(0, h.length - 16);
      out = out.map((_, j) => h[Math.max(0, h.length - 1 - this.sm.d[j])][j]);
      this.lastQ = Float64Array.from(out); this.gate = gate;
      return this.lastQ;
    }
    step(a, push = null) {
      const mj = this.mj, m = this.model, d = this.data, s = this.s;
      if (push) { d.qvel[0] += push[0]; d.qvel[1] += push[1]; }
      const jx = this.target(a), tb = 6 * this.torso;
      for (let i = 0; i < 6; i++) d.xfrc_applied[tb + i] = 0;
      d.xfrc_applied[tb] = this.ext[0]; d.xfrc_applied[tb + 1] = this.ext[1];
      for (let k = 0; k < s.N_SUB; k++) {
        const x = this.smX, v = this.smV;
        for (let j = 0; j < 10; j++) {
          const err = jx[j] - x[j];
          let vj = clip(err / this.sm.tau[j], -this.sm.vmax[j], this.sm.vmax[j]) * (Math.abs(err) >= this.sm.b[j] ? 1 : 0);
          if (s.SERVO_ACC > 0) { vj = v[j] + clip(vj - v[j], -s.SERVO_ACC * s.DT_PHYS, s.SERVO_ACC * s.DT_PHYS); v[j] = vj; }
          x[j] += vj * s.DT_PHYS;
          d.ctrl[j] = d.qpos[7 + j] + (x[j] - d.qpos[7 + j]);
        }
        mj.mj_step(m, d);
      }
      const t = this.torso * 9, R = d.xmat, gz = -R[t + 8], h = d.qpos[2] - this.q0[2];
      this.tilt = Math.acos(clip(-gz, -1, 1));
      this.fell = this.fell || -gz < 0.7 || h < -0.12;
      const by = (A, B) => { const dx = d.xipos[3 * A] - d.xipos[3 * B], dy = d.xipos[3 * A + 1] - d.xipos[3 * B + 1], dz = d.xipos[3 * A + 2] - d.xipos[3 * B + 2]; return R[t + 1] * dx + R[t + 4] * dy + R[t + 7] * dz; };
      this.gapWarn = Math.min(...this.seg.map(([l, r]) => by(l, r))) < this.colGapSeg || by(this.foot[0], this.foot[1]) < this.colGapFoot;
      this.t++;
      const o = this.observe();
      const fx = d.xfrc_applied[tb], fy = d.xfrc_applied[tb + 1];        // privileged rope force for the teacher (body frame / 8 N)
      this.priv = [(R[t] * fx + R[t + 3] * fy) / 8, (R[t + 1] * fx + R[t + 4] * fy) / 8];
      return o;
    }
    teacherAction(o) { return this.P.teacher(o, this.priv); }
  }

  const api = { SCurve, legIK, footPath, Policy, SimEnv, SKILL, DT };
  if (typeof module !== 'undefined') module.exports = api; else root.SharangSim = api;
})(typeof window !== 'undefined' ? window : globalThis);
