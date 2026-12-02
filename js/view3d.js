// 3D view of SHARANG: the real CAD parts (merged per body), posed every frame from the live MuJoCo body poses (z up).
// Drag the body = pull with a rope (force sent to the simulator); drag elsewhere = turn the view; hover a part = its joint.
(function () {
  'use strict';
  const T = window.THREE;
  const JOINT_BODY = ['hip_L', 'thigh_L', 'shank_L', 'ankle_L', 'foot_L', 'hip_R', 'thigh_R', 'shank_R', 'ankle_R', 'foot_R'];  // child body of each joint
  const css = k => getComputedStyle(document.documentElement).getPropertyValue(k).trim();

  class RobotView {
    constructor(canvas, meshIndex, meshBin, bodyNames, opts) {
      this.cv = canvas; this.opts = opts; this.bodyNames = bodyNames;
      this.renderer = new T.WebGLRenderer({ canvas, antialias: true });
      this.renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
      this.renderer.shadowMap.enabled = true; this.renderer.shadowMap.type = T.PCFSoftShadowMap;
      const sc = this.scene = new T.Scene();
      const cam = this.camera = new T.PerspectiveCamera(35, 1, 0.02, 30); cam.up.set(0, 0, 1);
      sc.add(new T.HemisphereLight(0xffffff, 0x8a8f99, 0.75));
      const sun = this.sun = new T.DirectionalLight(0xffffff, 0.75); sun.position.set(1.2, -1.6, 2.6);
      sun.castShadow = true; sun.shadow.mapSize.set(1024, 1024); const s = sun.shadow.camera; s.left = -0.6; s.right = 0.6; s.top = 0.6; s.bottom = -0.6; s.near = 0.5; s.far = 6;
      sc.add(sun); sc.add(sun.target);
      this.ground = new T.Mesh(new T.PlaneGeometry(40, 40), new T.MeshStandardMaterial({ roughness: 1 })); this.ground.receiveShadow = true; sc.add(this.ground);
      // robot: one Object3D per body, meshes in body frames
      this.bodies = {}; this.mats = {};
      for (const g of meshIndex.groups) {
        let obj = this.bodies[g.body];
        if (!obj) { obj = this.bodies[g.body] = new T.Object3D(); obj.matrixAutoUpdate = false; obj.userData.body = g.body; sc.add(obj); this.mats[g.body] = []; }
        const pos = new Float32Array(meshBin, g.pos, g.nv * 3);
        const idx = g.i32 ? new Uint32Array(meshBin, g.idx, g.nt * 3) : new Uint16Array(meshBin, g.idx, g.nt * 3);
        const geo = new T.BufferGeometry(); geo.setAttribute('position', new T.BufferAttribute(pos, 3)); geo.setIndex(new T.BufferAttribute(idx, 1)); geo.computeVertexNormals();
        const mat = new T.MeshStandardMaterial({ color: new T.Color(g.rgba[0], g.rgba[1], g.rgba[2]), roughness: 0.62, metalness: 0.05 });
        const mesh = new T.Mesh(geo, mat); mesh.castShadow = true; mesh.receiveShadow = true; mesh.userData.body = g.body;
        obj.add(mesh); this.mats[g.body].push(mat);
      }
      this.pickables = Object.values(this.bodies).flatMap(o => o.children);
      // rope
      this.ropeGeo = new T.BufferGeometry().setFromPoints([new T.Vector3(), new T.Vector3()]);
      this.rope = new T.Line(this.ropeGeo, new T.LineBasicMaterial({ color: 0xc8102e })); this.rope.visible = false; sc.add(this.rope);
      this.handle = new T.Mesh(new T.SphereGeometry(0.012, 16, 12), new T.MeshStandardMaterial({ color: 0xc8102e })); this.handle.visible = false; sc.add(this.handle);
      this.arrow = new T.ArrowHelper(new T.Vector3(1, 0, 0), new T.Vector3(), 0.15, 0xc8102e, 0.05, 0.03); this.arrow.visible = false; sc.add(this.arrow);
      this.cam = { theta: -0.95, phi: 0.3, r: 1.12, target: new T.Vector3(0, 0, 0.22) };
      this.ray = new T.Raycaster(); this.drag = null; this.hoverBody = null; this.lit = null;
      this.applyTheme();
      this.bind();
      this.ro = new ResizeObserver(() => this.resize()); this.ro.observe(canvas.parentElement); this.resize();
    }
    applyTheme() {
      const bg = new T.Color(css('--canvas') || '#f7f7f8');
      this.scene.background = bg; this.scene.fog = new T.Fog(bg, 2.2, 6);
      const c = document.createElement('canvas'); c.width = c.height = 512; const x = c.getContext('2d');
      x.fillStyle = css('--canvas') || '#f7f7f8'; x.fillRect(0, 0, 512, 512);
      x.strokeStyle = css('--rule') || '#dcdde1'; x.lineWidth = 1;
      for (let i = 0; i <= 512; i += 32) { x.beginPath(); x.moveTo(i, 0); x.lineTo(i, 512); x.stroke(); x.beginPath(); x.moveTo(0, i); x.lineTo(512, i); x.stroke(); }
      x.lineWidth = 2; x.strokeStyle = css('--sub') || '#888'; x.strokeRect(1, 1, 510, 510);
      const tex = new T.CanvasTexture(c); tex.wrapS = tex.wrapT = T.RepeatWrapping; tex.repeat.set(25, 25);   // 40 m / 25 = 1.6 m per tile, 10 cm squares
      this.ground.material.map = tex; this.ground.material.needsUpdate = true;
    }
    // ---------------------------------------------------------------- pose from MuJoCo data (row-major 3x3)
    update(d, extras) {
      const m = new T.Matrix4();
      for (let i = 1; i < this.bodyNames.length; i++) {
        const obj = this.bodies[this.bodyNames[i]]; if (!obj) continue;
        const R = d.xmat, p = d.xpos, b = 9 * i, q = 3 * i;
        m.set(R[b], R[b + 1], R[b + 2], p[q], R[b + 3], R[b + 4], R[b + 5], p[q + 1], R[b + 6], R[b + 7], R[b + 8], p[q + 2], 0, 0, 0, 1);
        obj.matrix.copy(m); obj.matrixWorldNeedsUpdate = true;
      }
      const ti = this.bodyNames.indexOf('torso'), tx = d.xipos[3 * ti], ty = d.xipos[3 * ti + 1], tz = d.xipos[3 * ti + 2];
      this.torsoP = new T.Vector3(tx, ty, tz);
      const k = 0.08; this.cam.target.x += (tx - this.cam.target.x) * k; this.cam.target.y += (ty - this.cam.target.y) * k;   // follow
      this.sun.position.set(tx + 1.2, ty - 1.6, 2.6); this.sun.target.position.set(tx, ty, 0);
      const f = extras.force, show = Math.hypot(f[0], f[1]) > 0.05;
      this.rope.visible = this.handle.visible = show;
      if (show) {
        const hp = extras.handle || new T.Vector3(tx + f[0] / 8 * 0.5, ty + f[1] / 8 * 0.5, tz);
        this.ropeGeo.setFromPoints([this.torsoP, hp]); this.handle.position.copy(hp); this.handleP = hp;
      }
      if (this.arrowT > 0) { this.arrowT -= 1 / 60; this.arrow.position.set(tx - this.arrowDir.x * 0.18, ty - this.arrowDir.y * 0.18, tz); this.arrow.visible = this.arrowT > 0; }
    }
    pushArrow(dx, dy) { this.arrowDir = new T.Vector3(dx, dy, 0).normalize(); this.arrow.setDirection(this.arrowDir); this.arrowT = 0.7; }
    highlight(link) {
      const body = link && link.type === 'joint' ? JOINT_BODY[link.i] : null;
      if (this.lit === body) return;
      if (this.lit) for (const mt of this.mats[this.lit] || []) mt.emissive.setRGB(0, 0, 0);
      this.lit = body;
      if (body) { const c = new T.Color(css('--act') || '#6a4ce2'); for (const mt of this.mats[body] || []) mt.emissive.copy(c).multiplyScalar(0.55); }
    }
    // ---------------------------------------------------------------- interaction
    ndc(e) { const r = this.cv.getBoundingClientRect(); return new T.Vector2((e.clientX - r.left) / r.width * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1); }
    pickBody(e) { this.ray.setFromCamera(this.ndc(e), this.camera); const h = this.ray.intersectObjects(this.pickables, false)[0]; return h ? h.object.userData.body : null; }
    planePoint(e, z) {
      this.ray.setFromCamera(this.ndc(e), this.camera);
      const pl = new T.Plane(new T.Vector3(0, 0, 1), -z), out = new T.Vector3();
      return this.ray.ray.intersectPlane(pl, out) ? out : null;
    }
    bind() {
      const cv = this.cv; let last = null, pinch = 0; const ptr = new Map();
      cv.addEventListener('pointerdown', e => {
        cv.setPointerCapture(e.pointerId); ptr.set(e.pointerId, [e.clientX, e.clientY]);
        if (ptr.size === 2) { const [a, b] = [...ptr.values()]; pinch = Math.hypot(a[0] - b[0], a[1] - b[1]); this.drag = 'pinch'; return; }
        const body = this.pickBody(e);
        if (body && this.torsoP) { this.drag = 'rope'; this.ropeZ = this.torsoP.z; this.opts.onRopeStart && this.opts.onRopeStart(); }
        else this.drag = 'orbit';
        last = [e.clientX, e.clientY];
      });
      const end = e => { ptr.delete(e.pointerId); if (this.drag === 'rope') this.opts.onRope(null); this.drag = null; last = null; };
      cv.addEventListener('pointerup', end); cv.addEventListener('pointercancel', end);
      cv.addEventListener('pointermove', e => {
        if (!this.drag) {
          const body = this.pickBody(e), j = JOINT_BODY.indexOf(body);
          if (body !== this.hoverBody) { this.hoverBody = body; this.opts.onHover(j >= 0 ? { type: 'joint', i: j } : null, e); }
          cv.style.cursor = body ? 'grab' : 'default';
          return;
        }
        ptr.set(e.pointerId, [e.clientX, e.clientY]);
        if (this.drag === 'pinch' && ptr.size === 2) { const [a, b] = [...ptr.values()], dd = Math.hypot(a[0] - b[0], a[1] - b[1]); this.cam.r = Math.min(4, Math.max(0.35, this.cam.r * pinch / dd)); pinch = dd; return; }
        if (this.drag === 'rope') {
          const p = this.planePoint(e, this.ropeZ); if (!p || !this.torsoP) return;
          const dx = p.x - this.torsoP.x, dy = p.y - this.torsoP.y, L = Math.hypot(dx, dy), N = Math.min(8, 20 * L);
          this.opts.onRope(L > 1e-3 ? [N * dx / L, N * dy / L] : [0, 0], p); return;
        }
        if (!last) return;
        const dx = e.clientX - last[0], dy = e.clientY - last[1]; last = [e.clientX, e.clientY];
        this.cam.theta -= dx * 0.006; this.cam.phi = Math.min(1.35, Math.max(0.05, this.cam.phi + dy * 0.005));
      });
      cv.addEventListener('pointerleave', () => { if (this.hoverBody) { this.hoverBody = null; this.opts.onHover(null); } });
      cv.addEventListener('wheel', e => { e.preventDefault(); this.userZoomed = true; this.cam.r = Math.min(4, Math.max(0.35, this.cam.r * Math.exp(e.deltaY * 0.0012))); }, { passive: false });
    }
    resize() {
      const p = this.cv.parentElement, W = p.clientWidth, H = p.clientHeight, asp = W / Math.max(1, H);
      this.renderer.setSize(W, H, false); this.camera.aspect = asp; this.camera.updateProjectionMatrix();
      if (!this.userZoomed) this.cam.r = asp < 1 ? Math.min(2.6, 1.3 / Math.max(0.45, asp)) : 1.12;   // whole 46 cm robot in view; portrait: step back further
    }
    project(v) { const p = v.clone().project(this.camera), r = this.cv.getBoundingClientRect(); return [(p.x + 1) / 2 * r.width, (1 - p.y) / 2 * r.height, p.z < 1]; }
    render() {
      const c = this.cam, t = c.target, cp = Math.cos(c.phi);
      this.camera.position.set(t.x + c.r * cp * Math.cos(c.theta), t.y + c.r * cp * Math.sin(c.theta), t.z + c.r * Math.sin(c.phi));
      this.camera.lookAt(t);
      this.renderer.render(this.scene, this.camera);
    }
  }
  window.RobotView = RobotView;
  window.JOINT_BODY = JOINT_BODY;
})();
