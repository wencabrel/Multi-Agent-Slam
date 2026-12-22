/* ConsensusMap viewer: replays a recorded two-session run from the exported results (scripts/viewer/build_scene.py).
   World coordinates are metres with z up; the scene graph is one group rotated so that z points up on screen.
   Nothing here is simulated: points, trajectories, errors, matches, LiDAR and camera frames all come from the export. */
"use strict";
(() => {
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const PI = Math.PI, clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const SRC = ["own", "placed", "fused"], STAGE_NAMES = ["Own frames", "Placed", "Fused"];
const COL = { day: 0x2bd4e6, night: 0xa48bfa, third: 0x5ee0a0, ref: 0xf06eb4, warn: 0xf4b73c };
const SCOL = [COL.day, COL.night, COL.third], LKEY = ["day", "night", "third"], SCSS = ["#2bd4e6", "#a48bfa", "#5ee0a0"], PID = ["d", "n", "t"];
const S = { T: 0, playing: true, speed: 8, stage: 0, goal: 0, mode: "explore", colour: 0, size: 2.6, preset: "orbit", maxT: 1, camSess: 0, camKind: "color", ready: false,
            L: { day: 1, night: 1, third: 1, radar: 1, lidarmap: 1, scan: 1, cam: 1, fov: 1, traj: 1, reftraj: 0, match: 1 } };
const D = { sess: [], man: null, ref: null };
const lerpAng = (a, b, w) => { let d = (b - a) % (2 * PI); if (d > PI) d -= 2 * PI; if (d < -PI) d += 2 * PI; return a + d * w; };
const fmtT = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const fmt = n => Math.round(n).toLocaleString("en-US");
function upper(arr, v, n = arr.length) { let lo = 0, hi = n; while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m] <= v) lo = m + 1; else hi = m; } return lo; }   // count of elements <= v

/* ---------- loading ---------- */
const FILES = ["pts_own", "pts_placed", "pts_fused", "pts_birth", "traj_own", "traj_placed", "traj_fused", "traj_ref", "head_own", "head_placed", "head_fused", "frame_t", "err", "scans", "scans_t"];
let loaded = 0, toLoad = 1;
function progress(msg) { $("#load-bar").style.width = `${(100 * loaded / toLoad).toFixed(0)}%`; if (msg) $("#load-msg").textContent = msg; }
async function getBuf(url) { const r = await fetch(url, { cache: "no-store" }); if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); const b = await r.arrayBuffer(); loaded++; progress(); return b; }
let BASE = "data/";   // one scene: data/, several: data/<name>/ (chosen by ?scene=)
async function pickScene() {
  const r = await fetch("data/scenes.json", { cache: "no-store" });
  if (!r.ok) return;
  const names = await r.json(), want = new URLSearchParams(location.search).get("scene"), cur = names.includes(want) ? want : names[0];
  BASE = `data/${cur}/`;
  const sel = document.createElement("select"); sel.id = "scene-select"; sel.className = "scene-name";
  for (const n of names) { const o = document.createElement("option"); o.value = n; o.textContent = n; sel.appendChild(o); }
  sel.value = cur; sel.onchange = () => { location.search = `?scene=${sel.value}`; };
  window.__sceneSel = sel;
}
async function load() {
  await pickScene();
  const man = await (await fetch(BASE + "manifest.json", { cache: "no-store" })).json();
  D.man = man; if (man.single) document.body.classList.add("single");
  if (man.sessions.length > 2) { document.body.classList.add("multi3", "nostory"); }
  if (man.no_fscore) document.body.classList.add("nofscore");
  if (!man.bytes) document.body.classList.add("nobytes");
  if (man.boxes) { document.body.classList.add("frames"); const lg = $("#leg-ref"); if (lg) lg.textContent = "LiDAR map accumulated along the LiDAR odometry"; const lt = $("#lbl-ref"); if (lt) lt.textContent = "LiDAR map (odometry)"; const sm = $("#lbl-ref-small"); if (sm) sm.textContent = ""; common.uFrame.value = 1; }
  if (!man.reference_map.points) document.body.classList.add("noref");
  if (man.hide_radar_map) {   // scenes that show the coloured LiDAR map (reference frame) instead of the sparse radar cloud: the drawn trajectory is the LiDAR reference path, so it runs on the map
    D.refFollow = true; S.L.radar = 0; S.L.traj = 1; S.L.reftraj = 0;
    S.size = 1.3; common.uSize.value = 1.3; common.uMaxPx.value = 3.5; const ps = $("#psize"); if (ps) ps.value = 1.3;   // a dense map seen from a few metres: smaller points keep the structure readable
    const rc = document.querySelector("[data-l=radar]"); if (rc) rc.checked = false;
    const rt = document.querySelector("[data-l=reftraj]"); if (rt) rt.checked = false;
    const tl = document.querySelector("[data-l=traj]"); if (tl) { tl.checked = true; const t = tl.parentElement.lastChild; if (t && t.nodeType === 3) t.textContent = "Trajectory (LiDAR reference path)"; }
  }
  if (man.sessions.every(s => !s.scans)) document.body.classList.add("noscan"); toLoad = 1 + man.sessions.length * FILES.length;
  if (window.__sceneSel) $("#scene-name").replaceWith(window.__sceneSel); else $("#scene-name").textContent = `${man.scene}`;
  D.ref = new Float32Array(await getBuf(BASE + man.reference_map.file));
  D.refBirth = man.reference_map.birth_file ? new Float32Array(await getBuf(BASE + man.reference_map.birth_file)) : null;   // scenes whose LiDAR map is revealed as it is seen
  if (man.sessions.some(s => s.rgb_file)) { const o = document.createElement("option"); o.value = "3"; o.textContent = man.camera_gray ? "Camera brightness (grayscale)" : "Camera RGB"; o.selected = true; $("#cmode").appendChild(o); S.colour = 3; common.uMode.value = 3; }
  const sf = man.reference_map.stage_files; D.refStage = sf ? { own: D.ref, placed: new Float32Array(await getBuf(BASE + sf.placed)), fused: new Float32Array(await getBuf(BASE + sf.fused)) } : null;   // the map moves with the Own / Placed / Fused stages, each point carried by the session that saw it
  if (sf) D.ref = new Float32Array(await getBuf(BASE + sf.own)), D.refStage.own = D.ref;
  D.refRgb = man.reference_map.rgb_file ? new Uint8Array(await getBuf(BASE + man.reference_map.rgb_file)) : null;   // LiDAR map coloured by the RGB camera
  if (D.refRgb || man.sessions.some(s => s.scans_rgb_file)) { const o = document.createElement("option"); o.value = "2"; o.textContent = "Camera colour"; o.selected = true; $("#lcmode").appendChild(o); common.uLMode.value = 2; }
  for (const [i, s] of man.sessions.entries()) {
    const o = { meta: s, n: s.frames };
    const bufs = await Promise.all(FILES.map(f => getBuf(`${BASE}${s.dir}/${f}.f32`)));
    FILES.forEach((f, k) => { o[f] = new Float32Array(bufs[k]); });
    o.npts = o.pts_birth.length;
    if (s.rgb_file) o.rgb = new Uint8Array(await getBuf(`${BASE}${s.dir}/${s.rgb_file}`));   // radar points coloured by the RGB camera
    if (man.boxes) { const bb = new Float32Array(await getBuf(`${BASE}${s.dir}/boxes.f32`)); o.boxes = bb; o.nbox = bb.length / 9;
      const rc = await fetch(`${BASE}${s.dir}/scans_cls.u8`, { cache: "no-store" }); if (rc.ok) o.scans_cls = Float32Array.from(new Uint8Array(await rc.arrayBuffer())); }
    if (s.scans_rgb_file) o.scans_rgb = new Uint8Array(await getBuf(`${BASE}${s.dir}/${s.scans_rgb_file}`));
    if (D.refFollow) { const r = o.traj_ref, h = new Float32Array(o.n); for (let f = 0; f < o.n; f++) { const a = Math.max(0, f - 8), b = Math.min(o.n - 1, f + 8); h[f] = Math.atan2(r[3 * b + 1] - r[3 * a + 1], r[3 * b] - r[3 * a]); } o.head_ref = h; }
    D.sess.push(o);
    progress(`Loaded ${s.name}`);
  }
  S.maxT = Math.max(...D.sess.map(s => s.meta.duration_s));
}

/* ---------- scene ---------- */
const canvas = $("#gl");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
renderer.setClearColor(0x070a11, 1);
const scene = new THREE.Scene();
const cam = new THREE.PerspectiveCamera(50, 1, .5, 2000); let maxR = 1500;
const W = new THREE.Group(); W.rotation.x = -PI / 2; scene.add(W);          // world (z up) -> three (y up)
const w2t = (x, y, z) => new THREE.Vector3(x, z, -y);
const common = { uStage: { value: 0 }, uTime: { value: 0 }, uSize: { value: 2.6 }, uMaxPx: { value: 9 }, uPx: { value: 1 }, uMode: { value: 0 }, uAgeMax: { value: 120 }, uFreshK: { value: .15 },
                 uScale: { value: 130 }, uGround: { value: 0 }, uHRange: { value: 12 }, uLMode: { value: 1 }, uFrame: { value: 0 }, uPre: { value: 0 } };
const VS = `
attribute vec3 aPlaced; attribute vec3 aFused; uniform float uMapStage; attribute float aBirth; attribute float aCls; attribute vec4 aRgb;
uniform float uStage,uTime,uSize,uMaxPx,uPx,uMode,uAgeMax,uFreshK,uScale,uGround,uHRange,uKind,uOpacity,uLMode,uFrame,uPre; uniform vec3 uColor;
varying vec3 vCol; varying float vA;
vec3 vivid(vec3 c){float l=dot(c,vec3(.299,.587,.114)); c=mix(vec3(l),c,1.5); c=clamp(pow(c,vec3(.8))*1.1,0.,1.); float m=dot(c,vec3(.299,.587,.114)); return clamp(c*max(1.0,.45/max(m,.04)),0.,1.);}   // mild saturation boost; dark pixels lifted only to a readable level, so foliage stays green and facades keep their tone
vec3 ramp(float h){h=clamp(h,0.0,1.0);vec3 a=vec3(.15,.35,.95),b=vec3(.10,.75,.55),c=vec3(.95,.65,.10),d=vec3(.90,.15,.20);
  return h<.33?mix(a,b,h/.33):(h<.66?mix(b,c,(h-.33)/.33):mix(c,d,(h-.66)/.34));}
void main(){
  vec3 p=position;
  if(uKind<.5 || (uKind<1.5 && uMapStage>.5)){ p = uStage<1.0 ? mix(position,aPlaced,uStage) : mix(aPlaced,aFused,uStage-1.0); }
  vec4 mv=modelViewMatrix*vec4(p,1.0); gl_Position=projectionMatrix*mv;
  float h=(p.z-uGround)/uHRange; vec3 col; float a=uOpacity; float fresh=0.0;
  if(uKind<.5){
    float age=uPre>.5?0.0:max(uTime-aBirth,0.0); fresh=uPre>.5?0.0:exp(-age*uFreshK);
    col=uColor;
    if(uMode>2.5) col=aRgb.a>.5?vivid(aRgb.rgb):vec3(.34,.40,.52); else if(uMode>1.5) col=ramp(h); else if(uMode>.5) col=mix(vec3(.30,.92,.46),vec3(.30,.30,.34),clamp(age/uAgeMax,0.,1.));
    col=mix(col,vec3(1.0),fresh*.35); a*=mix(.95,.5,clamp(age/uAgeMax,0.,1.));
  } else if(uKind<1.5){ col=uLMode>1.5 ? (aRgb.a>.9 ? vivid(aRgb.rgb) : (aRgb.a>.35 ? vivid(aRgb.rgb)*.6 : (aRgb.a>.1 ? vivid(aRgb.rgb)*.4 : vec3(.15,.16,.19)))) : uLMode>.5 ? ramp(h)*.9 : vec3(.56,.63,.76)*(.5+.5*clamp(h,0.,1.)); }
  else { col=(uFrame>.5 && uLMode>.5) ? ramp(h) : vec3(1.0,.78,.30); if(uLMode>1.5 && aRgb.a>.5) col=vivid(aRgb.rgb);
    if(aCls>.5){ col = aCls<1.5?vec3(.96,.72,.24):(aCls<2.5?vec3(1.0,.36,.54):(aCls<3.5?vec3(.38,.90,.63):(aCls<4.5?vec3(.71,.55,1.0):vec3(.9,.93,.97)))); } }
  vCol=col; vA=a;
  float size=uKind<.5?uSize*(1.0+fresh*1.0):(uKind<1.5?uSize*(uLMode>1.5?(aRgb.a>.9?1.15:(aRgb.a>.1?.9:.6)):.55):(aCls>.5?uSize*1.6:uSize*.9));
  gl_PointSize=clamp(size*uPx*(uScale/-mv.z),1.0,uMaxPx*uPx);
}`;
const FS = `varying vec3 vCol; varying float vA;
void main(){vec2 c=gl_PointCoord-.5;float d=dot(c,c);if(d>.25)discard;gl_FragColor=vec4(vCol,smoothstep(.25,.04,d)*vA);}`;
function pmat(kind, opacity, color, additive) {
  return new THREE.ShaderMaterial({ vertexShader: VS, fragmentShader: FS, transparent: true, depthWrite: false, blending: additive ? THREE.AdditiveBlending : THREE.NormalBlending,
    uniforms: Object.assign({}, common, { uKind: { value: kind }, uOpacity: { value: opacity }, uColor: { value: new THREE.Color(color) } }) });
}
const O = { radar: [], scan: [], traj: [], fut: [], refT: [], veh: [], fan: [], bytes: [] };     // scene objects by session
const BOX_COL = [0xf4b73c, 0xff5c8a, 0x62e6a0, 0xb48cff, 0xe7ecf6], BOX_CAP = 80;
let boxLines, lidarPts, matchLines, frustum, camTex, camCv, camCtx, pulses = [], ground, grid, ctl, edges = [];

function buildScene() {
  const man = D.man, rb = man.reference_map.bounds, gz = man.reference_map.ground_z;
  const span = Math.max(rb[1][0] - rb[0][0], rb[1][1] - rb[0][1]), big = span > 450 ? span / 300 : 1;   // km-scale scenes: larger ground, farther camera limits, bigger points
  cam.far = Math.max(2000, span * 6); cam.updateProjectionMatrix(); common.uScale.value = (man.boxes ? 55 : 130) * big; maxR = Math.max(1500, span * 3);
  common.uGround.value = gz; common.uHRange.value = clamp(rb[1][2] - gz, 6, 25);
  ground = new THREE.Mesh(new THREE.PlaneGeometry(Math.max(900, span * 3), Math.max(900, span * 3)), new THREE.MeshBasicMaterial({ color: 0x0a0f18 }));
  ground.position.set((rb[0][0] + rb[1][0]) / 2, (rb[0][1] + rb[1][1]) / 2, gz - .05); W.add(ground);
  grid = new THREE.GridHelper(Math.max(600, span * 1.5), Math.round(Math.max(600, span * 1.5) / 5), 0x1b2538, 0x111827); grid.rotation.x = PI / 2; grid.position.set(ground.position.x, ground.position.y, gz); W.add(grid);
  // LiDAR reference map
  const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(D.ref, 3)); if (D.refRgb) g.setAttribute("aRgb", new THREE.BufferAttribute(D.refRgb, 4, true)); g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 5000);
  if (D.refStage) { g.setAttribute("aPlaced", new THREE.BufferAttribute(D.refStage.placed, 3)); g.setAttribute("aFused", new THREE.BufferAttribute(D.refStage.fused, 3)); }
  lidarPts = new THREE.Points(g, pmat(1, .8, 0xffffff, false)); lidarPts.material.uniforms.uMapStage = { value: D.refStage ? 1 : 0 }; W.add(lidarPts);
  edges = man.edges.map(e => Object.assign({ sa: 0, sb: 1, act: Math.max(e.ta, e.tb) }, e)).sort((x, y) => x.act - y.act);
  D.sess.forEach((s, i) => {
    const col = SCOL[i];
    const rg = new THREE.BufferGeometry();
    rg.setAttribute("position", new THREE.BufferAttribute(s.pts_own, 3)); rg.setAttribute("aPlaced", new THREE.BufferAttribute(s.pts_placed, 3));
    rg.setAttribute("aFused", new THREE.BufferAttribute(s.pts_fused, 3)); rg.setAttribute("aBirth", new THREE.BufferAttribute(s.pts_birth, 1)); if (s.rgb) rg.setAttribute("aRgb", new THREE.BufferAttribute(s.rgb, 4, true));
    rg.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 5000); rg.setDrawRange(0, 0);
    const rp = new THREE.Points(rg, pmat(0, .9, col, false)); W.add(rp); O.radar.push(rp); if (D.refRgb) radarOp();
    // live LiDAR sweep (reference world)
    const sg = new THREE.BufferGeometry(); sg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(s.meta.scan_points * 3), 3)); sg.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 5000);
    sg.setAttribute("aCls", new THREE.BufferAttribute(new Float32Array(s.meta.scan_points), 1)); sg.setAttribute("aRgb", new THREE.BufferAttribute(new Uint8Array(4 * s.meta.scan_points), 4, true));
    const sp = new THREE.Points(sg, pmat(2, .85, 0xffffff, true)); W.add(sp); O.scan.push(sp); s.scanIdx = -1;
    // trajectories: past bright, whole run faint
    const lg = new THREE.BufferGeometry(); lg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(s.n * 3), 3));
    const past = new THREE.Line(lg, new THREE.LineBasicMaterial({ color: col })), fut = new THREE.Line(lg, new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: .2 }));
    past.frustumCulled = fut.frustumCulled = false; W.add(fut, past); O.traj.push(past); O.fut.push(fut);
    const rl = new THREE.BufferGeometry(); rl.setAttribute("position", new THREE.BufferAttribute(s.traj_ref, 3));
    const rt = new THREE.Line(rl, new THREE.LineBasicMaterial({ color: COL.ref, transparent: true, opacity: .8 })); rt.frustumCulled = false; W.add(rt); O.refT.push(rt);
    O.veh.push(makeVehicle(col));
  });
  // place-match lines + message pulses
  const mg = new THREE.BufferGeometry(); mg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(edges.length * 6), 3));
  matchLines = new THREE.LineSegments(mg, new THREE.LineBasicMaterial({ color: COL.warn, transparent: true, opacity: .85 })); matchLines.frustumCulled = false; W.add(matchLines);
  for (let k = 0; k < 10; k++) { const m = new THREE.Mesh(new THREE.SphereGeometry(.9, 12, 8), new THREE.MeshBasicMaterial({ color: 0x62e6a0 })); m.visible = false; W.add(m); pulses.push({ m, t0: 0, a: null, b: null, on: false }); }
  // camera frustum with the live camera image
  camCv = document.createElement("canvas"); camCv.width = 384; camCv.height = 216; camCtx = camCv.getContext("2d"); camCtx.fillStyle = "#111"; camCtx.fillRect(0, 0, 384, 216);
  camTex = new THREE.CanvasTexture(camCv);
  frustum = new THREE.Group();
  const hw = 3.6, hh = 2.0, X = 7, zc = 1.3, ap = new THREE.Vector3(.4, 0, zc);
  const c4 = [[X, hw, zc + hh], [X, -hw, zc + hh], [X, -hw, zc - hh], [X, hw, zc - hh]].map(v => new THREE.Vector3(...v)), segs = [];
  c4.forEach((q, i) => segs.push(ap, q, q, c4[(i + 1) % 4]));
  frustum.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(segs), new THREE.LineBasicMaterial({ color: COL.warn, transparent: true, opacity: .8 })));
  const pg = new THREE.BufferGeometry();
  pg.setAttribute("position", new THREE.Float32BufferAttribute([X, hw, zc + hh, X, -hw, zc + hh, X, -hw, zc - hh, X, hw, zc - hh], 3));
  pg.setAttribute("uv", new THREE.Float32BufferAttribute([0, 1, 1, 1, 1, 0, 0, 0], 2)); pg.setIndex([0, 1, 2, 0, 2, 3]);
  frustum.add(new THREE.Mesh(pg, new THREE.MeshBasicMaterial({ map: camTex, side: THREE.DoubleSide })));
  W.add(frustum);
  // labelled object boxes (frame scenes)
  { const g = new THREE.BufferGeometry(); g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(BOX_CAP * 24 * 3), 3));
    g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(BOX_CAP * 24 * 3), 3)); g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 5000); g.setDrawRange(0, 0);
    boxLines = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ vertexColors: true })); boxLines.visible = false; W.add(boxLines); }
  // camera framing
  const cx = (rb[0][0] + rb[1][0]) / 2, cy = (rb[0][1] + rb[1][1]) / 2, ext = man.boxes ? 110 : Math.max(rb[1][0] - rb[0][0], rb[1][1] - rb[0][1]);
  ctl = { tx: cx, ty: gz, tz: -cy, r: ext * (big > 1 ? 1.5 : 1.0), th: .7, ph: 1.0, home: { tx: cx, tz: -cy, r: ext * (big > 1 ? 1.5 : 1.0) } };
  O.edgeExt = ext;
  // km-scale scenes: the orbit/top views frame the area covered so far, so the map is seen growing along the route
  O.grow = big > 1 ? SRC.map(k => D.sess.map(s => { const n = s.n, a = D.refFollow ? s.traj_ref : s["traj_" + k], c = new Float32Array(4 * n); let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    for (let f = 0; f < n; f++) { x0 = Math.min(x0, a[3 * f]); x1 = Math.max(x1, a[3 * f]); y0 = Math.min(y0, a[3 * f + 1]); y1 = Math.max(y1, a[3 * f + 1]); c.set([x0, x1, y0, y1], 4 * f); } return c; })) : null;
  setTraj(0); setPreset("orbit");
}
function makeVehicle(color) {
  const g = new THREE.Group();
  const cone = new THREE.Mesh(new THREE.ConeGeometry(.9, 2.8, 16).rotateZ(-PI / 2), new THREE.MeshBasicMaterial({ color })); cone.position.z = 1.0; g.add(cone);
  const ring = new THREE.Mesh(new THREE.RingGeometry(1.7, 2.0, 32), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: .6, side: THREE.DoubleSide })); ring.position.z = .08; g.add(ring);
  const R = 30, a0 = -PI / 3, n = 24, fp = [0, 0, .1], edge = [new THREE.Vector3(0, 0, .12)];
  for (let i = 0; i <= n; i++) { const a = a0 + i * (2 * PI / 3) / n; fp.push(R * Math.cos(a), R * Math.sin(a), .1); edge.push(new THREE.Vector3(R * Math.cos(a), R * Math.sin(a), .12)); }
  const fg = new THREE.BufferGeometry(); fg.setAttribute("position", new THREE.Float32BufferAttribute(fp, 3));
  const idx = []; for (let i = 1; i <= n; i++) idx.push(0, i, i + 1); fg.setIndex(idx);
  const wedge = new THREE.Mesh(fg, new THREE.MeshBasicMaterial({ color, transparent: true, opacity: .05, side: THREE.DoubleSide, depthWrite: false }));
  const outline = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(edge), new THREE.LineBasicMaterial({ color, transparent: true, opacity: .4 }));
  g.add(wedge, outline); g.userData = { wedge, outline }; W.add(g); O.fan.push([wedge, outline]); return g;
}

/* ---------- labelled boxes (frame scenes) ---------- */
const BOX_EDGES = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
let boxFrame = -1;
function updateBoxes(T) {
  if (!D.man.boxes) { if (boxLines) boxLines.visible = false; return; }
  const s = D.sess[0], f = frameIdx(0, T); boxLines.visible = !!S.L.box && !!S.L.day;
  if (f === boxFrame) return; boxFrame = f;
  const pos = boxLines.geometry.attributes.position, col = boxLines.geometry.attributes.color, B = s.boxes; let n = 0, lo = 0, hi = s.nbox;
  while (lo < hi) { const m = (lo + hi) >> 1; if (B[9 * m] < f) lo = m + 1; else hi = m; }
  const counts = {}, cls = D.man.classes;
  for (let k = lo; k < s.nbox && B[9 * k] === f && n < BOX_CAP; k++, n++) {
    const [ci, cx, cy, cz, l, w, hh, yaw] = [B[9 * k + 1], B[9 * k + 2], B[9 * k + 3], B[9 * k + 4], B[9 * k + 5], B[9 * k + 6], B[9 * k + 7], B[9 * k + 8]];
    const co = new THREE.Color(BOX_COL[ci] ?? 0xe7ecf6), c = Math.cos(yaw), sn = Math.sin(yaw), cr = [], xs = [[l, w], [l, -w], [-l, -w], [-l, w]];
    for (const z of [0, hh]) for (const [x, y] of xs) cr.push([cx + (x / 2) * c - (y / 2) * sn, cy + (x / 2) * sn + (y / 2) * c, cz + z]);
    BOX_EDGES.forEach(([a, b], e) => { const o = (n * 12 + e) * 6; pos.array.set(cr[a], o); pos.array.set(cr[b], o + 3); col.array.set([co.r, co.g, co.b, co.r, co.g, co.b], o); });
    counts[cls[ci]] = (counts[cls[ci]] || 0) + 1;
  }
  pos.needsUpdate = col.needsUpdate = true; boxLines.geometry.setDrawRange(0, n * 24);
  $("#objcard").innerHTML = cls.map((nm, i) => counts[nm] ? `<div class="kv"><span><span class="sw" style="--c:#${BOX_COL[i].toString(16).padStart(6, "0")}"></span>${nm}</span><b>${counts[nm]}</b></div>` : "").join("") || "<div class='kv'><span>no labelled object</span><b>0</b></div>";
}

/* ---------- stage geometry (CPU): trajectories, vehicles, match lines ---------- */
function stagePair(stage) { const a = clamp(stage, 0, 2), k = a < 1 ? 0 : 1; return [SRC[k], SRC[k + 1], a - k]; }
function posAt(i, f, stage, out, odo) {
  const s = D.sess[i];
  if (D.refFollow && !odo) { out.x = s.traj_ref[3 * f]; out.y = s.traj_ref[3 * f + 1]; out.z = s.traj_ref[3 * f + 2]; return out; }   // the map is in the reference frame: the vehicle and camera ride the reference path
  const [A, B, w] = stagePair(stage), a = s["traj_" + A], b = s["traj_" + B];
  out.x = a[3 * f] * (1 - w) + b[3 * f] * w; out.y = a[3 * f + 1] * (1 - w) + b[3 * f + 1] * w; out.z = a[3 * f + 2] * (1 - w) + b[3 * f + 2] * w; return out;
}
function headAt(i, f, stage) { const s = D.sess[i]; if (D.refFollow) return s.head_ref[f]; const [A, B, w] = stagePair(stage); return lerpAng(s["head_" + A][f], s["head_" + B][f], w); }
function setTraj(stage) {
  D.sess.forEach((s, i) => { const arr = O.traj[i].geometry.attributes.position.array, p = { x: 0, y: 0, z: 0 };
    for (let f = 0; f < s.n; f++) { posAt(i, f, stage, p); arr[3 * f] = p.x; arr[3 * f + 1] = p.y; arr[3 * f + 2] = p.z + .15; }
    O.traj[i].geometry.attributes.position.needsUpdate = true; });
}
const frameIdx = (i, T) => clamp(upper(D.sess[i].frame_t, T) - 1, 0, D.sess[i].n - 1);

/* ---------- orbit camera ---------- */
let goal = null, follow = -1, userDrag = false, drag = null;
function applyCam() { const sp = Math.sin(ctl.ph); cam.position.set(ctl.tx + ctl.r * sp * Math.cos(ctl.th), ctl.ty + ctl.r * Math.cos(ctl.ph), ctl.tz + ctl.r * sp * Math.sin(ctl.th)); cam.lookAt(ctl.tx, ctl.ty, ctl.tz); }
function setPreset(p) {
  if (p === "chase1" && D.sess.length < 2) return;
  if (p === "chase2" && D.sess.length < 3) return;
  S.preset = p; goal = null; follow = -1;
  $$("#presets .btn").forEach(b => b.classList.toggle("on", b.dataset.p === p));
  if (p === "top") goal = { tx: ctl.home.tx, tz: ctl.home.tz, r: ctl.home.r * 1.1, th: ctl.th, ph: .02 };
  else if (p === "orbit") goal = { tx: ctl.home.tx, tz: ctl.home.tz, r: ctl.home.r, th: ctl.th, ph: 1.0 };
  else if (p === "chase0") follow = 0; else if (p === "chase1") follow = 1; else if (p === "chase2") follow = 2;
}
function flyTo(x, y, z, r) { S.preset = "free"; follow = -1; $$("#presets .btn").forEach(b => b.classList.toggle("on", b.dataset.p === "free")); goal = { tx: x, tz: -y, r, th: ctl.th, ph: .95 }; }
function updateCam(dt) {
  const k = 1 - Math.exp(-dt * 3.2);
  if (S.preset === "orbit" && !userDrag) ctl.th += dt * .05;
  if (follow >= 0 && !userDrag) { const i = follow, f = frameIdx(i, S.T), p = posAt(i, f, S.stage, { x: 0, y: 0, z: 0 }), h = headAt(i, f, S.stage); goal = { tx: p.x, tz: -p.y, r: 45, th: PI - h, ph: 1.15 }; }
  if (O.grow && !userDrag && (S.preset === "orbit" || S.preset === "top")) {
    let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    D.sess.forEach((s, i) => { { const c = O.grow[clamp(Math.round(S.stage), 0, 2)][i], f = frameIdx(i, S.T); x0 = Math.min(x0, c[4 * f]); x1 = Math.max(x1, c[4 * f + 1]); y0 = Math.min(y0, c[4 * f + 2]); y1 = Math.max(y1, c[4 * f + 3]); } });
    const ext = Math.max(x1 - x0, y1 - y0) + 50;
    goal = { tx: (x0 + x1) / 2, tz: -(y0 + y1) / 2, r: Math.min(ctl.home.r * 1.1, ext * (S.preset === "top" ? 1.05 : 1.15)), th: ctl.th, ph: S.preset === "top" ? .02 : 1.0 };
  }
  if (goal) { ctl.tx += (goal.tx - ctl.tx) * k; ctl.tz += (goal.tz - ctl.tz) * k; ctl.r += (goal.r - ctl.r) * k; ctl.ph += (goal.ph - ctl.ph) * k; ctl.th += (lerpAng(ctl.th, goal.th, 1) - ctl.th) * k; }
  applyCam();
}
canvas.addEventListener("pointerdown", e => { drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey }; userDrag = true; goal = null; follow = -1;
  if (S.preset !== "orbit") { S.preset = "free"; $$("#presets .btn").forEach(b => b.classList.toggle("on", b.dataset.p === "free")); } canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointermove", e => { if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
  if (drag.pan) { const k = ctl.r * .0016, sn = Math.sin(ctl.th), cs = Math.cos(ctl.th); ctl.tx += -sn * dx * k - cs * dy * k; ctl.tz += cs * dx * k - sn * dy * k; }
  else { ctl.th -= dx * .006; ctl.ph = clamp(ctl.ph - dy * .006, .02, 1.5); } });
canvas.addEventListener("pointerup", () => { drag = null; userDrag = false; });
canvas.addEventListener("contextmenu", e => e.preventDefault());
canvas.addEventListener("wheel", e => { e.preventDefault(); ctl.r = clamp(ctl.r * Math.exp(e.deltaY * .0012), 5, maxR); goal = null; }, { passive: false });

/* ---------- camera images (real frames of the session) ---------- */
const camData = [{}, {}, {}], bmpCache = new Map(); let camWant = "", camShown = "";
async function loadCameras() {
  if (D.man.no_camera) { document.body.classList.add("nocam"); S.L.cam = 0; return; }
  for (const [i, s] of D.man.sessions.entries()) {
    try {
      const idx = await (await fetch(`${BASE}${s.dir}/cam_index.json`, { cache: "no-store" })).json();
      for (const k of Object.keys(idx.streams)) { const buf = await (await fetch(`${BASE}${s.dir}/cam_${k}.bin`, { cache: "no-store" })).arrayBuffer(); const st = idx.streams[k];
        camData[i][k] = { t: Float32Array.from(st.t), off: st.off, len: st.len, buf }; }
      if (!idx.streams.ir) { const b = $('#pip [data-ck=ir]'); if (b) b.style.display = 'none'; }
    } catch (e) { $("#pipinfo").textContent = "camera frames not available"; document.body.classList.add("nocam"); S.L.cam = 0; }
  }
}
function camFrame(i, k, T) { const c = camData[i][k]; if (!c) return null; let j = upper(c.t, T) - 1; j = clamp(j, 0, c.t.length - 1); return { j, t: c.t[j] }; }
async function getBitmap(i, k, j) {
  const key = `${i}|${k}|${j}`; if (bmpCache.has(key)) return bmpCache.get(key);
  const c = camData[i][k], blob = new Blob([c.buf.slice(c.off[j], c.off[j] + c.len[j])], { type: "image/jpeg" });
  const p = createImageBitmap(blob); bmpCache.set(key, p); if (bmpCache.size > 60) bmpCache.delete(bmpCache.keys().next().value); return p;
}
const pip = $("#pipc"), pipCtx = pip.getContext("2d");
async function updateCamera() {
  const f = camFrame(S.camSess, S.camKind, S.T); if (!f) return;
  const key = `${S.camSess}|${S.camKind}|${f.j}`; if (key === camShown || key === camWant) return; camWant = key;
  const bmp = await getBitmap(S.camSess, S.camKind, f.j); if (camWant !== key) return; camShown = key;
  pipCtx.drawImage(bmp, 0, 0, pip.width, pip.height); camCtx.drawImage(bmp, 0, 0, camCv.width, camCv.height); camTex.needsUpdate = true;
  $("#pipinfo").textContent = `${D.sess[S.camSess].meta.name} · ${S.camKind === "ir" ? "infrared" : "colour"} · t = ${f.t.toFixed(1)} s · frame ${f.j + 1}/${camData[S.camSess][S.camKind].t.length}`;
}

/* ---------- charts ---------- */
const SPCOL = ["#8793ab", "#f4b73c", "#62e6a0"];
function fitCanvas(cv) { const dpr = Math.min(2, devicePixelRatio || 1), w = cv.clientWidth, h = cv.clientHeight; if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); } const c = cv.getContext("2d"); c.setTransform(dpr, 0, 0, dpr, 0, 0); return [c, w, h]; }
function errChart(cv, i) {
  const [c, w, h] = fitCanvas(cv); c.clearRect(0, 0, w, h); const s = D.sess[i]; if (!s || !w) return;
  let mx = 0; for (let k = 0; k < 3; k++) for (let f = 0; f < s.n; f += 3) mx = Math.max(mx, s.err[k * s.n + f]); mx = Math.max(mx * 1.08, .5);
  c.strokeStyle = "#1a2336"; c.lineWidth = 1; for (let g = 1; g < 4; g++) { c.beginPath(); c.moveTo(0, h * g / 4); c.lineTo(w, h * g / 4); c.stroke(); }
  for (let k = 0; k < 3; k++) { c.beginPath(); const step = Math.max(1, Math.floor(s.n / w));
    for (let f = 0, x = 0; f < s.n; f += step, x++) { const X = f / (s.n - 1) * w, Y = h - 3 - (s.err[k * s.n + f] / mx) * (h - 10); f ? c.lineTo(X, Y) : c.moveTo(X, Y); }
    c.strokeStyle = SPCOL[k]; c.lineWidth = k === Math.round(S.stage) ? 2 : 1.1; c.globalAlpha = k === Math.round(S.stage) ? 1 : .55; c.stroke(); c.globalAlpha = 1; }
  const f = frameIdx(i, S.T), cx = f / (s.n - 1) * w; c.strokeStyle = "#e7ecf6"; c.beginPath(); c.moveTo(cx, 0); c.lineTo(cx, h); c.stroke();
  c.fillStyle = "#8793ab"; c.font = "10px IBM Plex Mono, monospace"; c.fillText(mx.toFixed(1) + " m", w - 44, 10);
}
let bytesCurve = null;
function bytesChart(cv) {
  const [c, w, h] = fitCanvas(cv); c.clearRect(0, 0, w, h); if (!bytesCurve || !w) return;
  const total = bytesCurve.cum[bytesCurve.cum.length - 1] || 1; c.beginPath();
  bytesCurve.ev.forEach((t, k) => { const X = t / S.maxT * w, Y = h - 3 - (bytesCurve.cum[k] / total) * (h - 10); k ? c.lineTo(X, Y) : c.moveTo(X, Y); });
  c.strokeStyle = "#62e6a0"; c.lineWidth = 1.6; c.stroke(); const cx = S.T / S.maxT * w; c.strokeStyle = "#e7ecf6"; c.lineWidth = 1; c.beginPath(); c.moveTo(cx, 0); c.lineTo(cx, h); c.stroke();
  c.fillStyle = "#8793ab"; c.font = "10px IBM Plex Mono, monospace"; c.fillText(total.toFixed(1) + " kB", w - 52, 10);
}
function buildBytes() {
  const per = (D.man.bytes && D.man.bytes.sessions && D.man.bytes.sessions["0"].bytes_per_keyframe_broadcast || 552) / 1000, ev = [];
  D.man.sessions.forEach(s => s.keyframe_t.forEach(t => ev.push(t))); ev.sort((a, b) => a - b);
  bytesCurve = { ev, per, cum: ev.map((_, k) => (k + 1) * per) };
}
const tl = $("#tl"); let tlDrag = false;
function timeline() {
  const [c, w, h] = fitCanvas(tl); c.clearRect(0, 0, w, h); if (!w) return;
  const x0 = 6, x1 = w - 6, tx = t => x0 + (x1 - x0) * t / S.maxT, ns = D.sess.length, laneH = ns > 2 ? 12 : 16, ys = D.sess.map((_, i) => 8 + i * (laneH + (ns > 2 ? 6 : 12)));
  c.font = "10px IBM Plex Mono, monospace";
  D.sess.forEach((s, i) => { const y = ys[i], end = tx(s.meta.duration_s); c.fillStyle = "#141c2c"; c.fillRect(x0, y, end - x0, laneH);
    c.fillStyle = SCSS[i]; c.globalAlpha = .75; c.fillRect(x0, y, clamp(tx(Math.min(S.T, s.meta.duration_s)) - x0, 0, end - x0), laneH); c.globalAlpha = 1;
    s.meta.keyframe_t.forEach(t => { c.fillStyle = "#ffffff30"; c.fillRect(tx(t), y + laneH - 4, 1, 4); });
    c.fillStyle = "#0b0f17"; c.fillText(s.meta.name, x0 + 6, y + 11); });
  edges.forEach(e => { const x = tx(e.act); c.fillStyle = S.T >= e.act ? "#f4b73c" : "#f4b73c55"; c.beginPath(); c.moveTo(x, ys[e.sb] + laneH + 2); c.lineTo(x - 3, ys[e.sb] + laneH + 7); c.lineTo(x + 3, ys[e.sb] + laneH + 7); c.closePath(); c.fill(); });
  c.fillStyle = "#566178"; for (let t = 0; t <= S.maxT; t += 60) { c.fillRect(tx(t), h - 12, 1, 4); c.fillText(fmtT(t), tx(t) + 3, h - 3); }
  c.fillStyle = "#e7ecf6"; c.fillRect(tx(S.T) - 1, 2, 2, h - 14);
}
function seekEvent(e) { const r = tl.getBoundingClientRect(); S.T = clamp((e.clientX - r.left - 6) / (r.width - 12), 0, 1) * S.maxT; prevT = S.T; }
tl.addEventListener("pointerdown", e => { tlDrag = true; tl.setPointerCapture(e.pointerId); seekEvent(e); });
tl.addEventListener("pointermove", e => { if (tlDrag) seekEvent(e); });
tl.addEventListener("pointerup", () => { tlDrag = false; });

/* ---------- panels ---------- */
const FILL = { own: "own frames", placed: "placed", fused: "fused" };
function buildPanels() {
  const m = D.man.metrics, rows = [], frows = [];
  if (m) {
    const ate = m.ate_m, key = { own: "odometry (each session aligned to its own reference)", placed: "placement (one joint alignment)", fused: "fused (one joint alignment)" }, names = D.man.sessions.map(s => s.name);
    if (names.length > 2) $("#tbl-ate thead tr").innerHTML = "<th>stage</th>" + names.map(n => `<th>${n}</th>`).join("");
    SRC.forEach(k => { const a = ate[key[k]]; rows.push(`<tr data-s="${k}"><td>${FILL[k]}</td>${names.map(n => `<td>${a && a[n] != null ? a[n].toFixed(2) : "–"}</td>`).join("")}</tr>`); });
    const fp = m.fscore_per_session || {};
    [["own", null], ["placed", "placement"], ["fused", "fused"]].forEach(([k, kk]) => { const v = kk && fp[kk]; frows.push(`<tr data-s="${k}"><td>${FILL[k]}</td><td>${v ? v[names[0]].fscore.toFixed(3) : "n/a"}</td><td>${v ? v[names[1]].fscore.toFixed(3) : "n/a"}</td></tr>`); });
  }
  if (D.man.single) {
    const nm = D.man.sessions[0].name;
    const rm = D.man.rmse_recomputed_m[nm]; if (rm) rows.push(`<tr data-s="own"><td>odometry vs reference</td><td>${rm.own.toFixed(2)}</td></tr>`);
    $("#tbl-ate thead tr").innerHTML = "<th>after one rigid alignment</th><th>RMSE m</th>";
    $("#name-day").textContent = nm; $("#card-day").textContent = nm; $("#leg-day").textContent = `${nm} radar`; $("#err-day").textContent = `Error over time, ${nm} (m)`;
  }
  $("#tbl-ate tbody").innerHTML = rows.join(""); $("#tbl-f tbody").innerHTML = frows.join("");
  const b = D.man.bytes; $("#f-msg").textContent = b ? Object.values(b.sessions).reduce((s, x) => s + x.edge_messages, 0) : "–"; $("#f-sup").textContent = b ? b.supporting_edges : (D.man.placement_support_edges ? Object.values(D.man.placement_support_edges)[0] : "–");
  const list = $("#mlist"); list.innerHTML = "";
  edges.forEach((e, k) => { const d = document.createElement("div"); d.className = "cl"; d.dataset.k = k; d.innerHTML = `<span class="sw" style="--c:var(--warn)"></span>${D.sess[e.sa].meta.name} ${fmtT(e.ta)} ↔ ${D.sess[e.sb].meta.name} ${fmtT(e.tb)}<em>pending</em>`;
    d.onclick = () => { S.T = Math.min(S.maxT, e.act + .5); prevT = S.T; const p = posAt(e.sa, clamp(upper(D.sess[e.sa].frame_t, e.ta) - 1, 0, D.sess[e.sa].n - 1), S.stage, { x: 0, y: 0, z: 0 }); flyTo(p.x, p.y, p.z, 90); }; list.appendChild(d); });
  buildBytes();
}
function updatePanels() {
  const T = S.T, st = clamp(S.stage, 0, 2), cur = SRC[Math.round(st)];
  D.sess.forEach((s, i) => { const p = PID[i], f = frameIdx(i, T), done = T > s.meta.duration_s;
    $(`#${p}-pts`).textContent = fmt(upper(s.pts_birth, T)); $(`#n-${LKEY[i]}`).textContent = $(`#${p}-pts`).textContent + " pts";
    $(`#${p}-t`).textContent = `${fmtT(Math.min(T, s.meta.duration_s))} / ${fmtT(s.meta.duration_s)}${done ? " (done)" : ""}`;
    const a = posAt(i, Math.max(0, f - 10), st, { x: 0, y: 0, z: 0 }), b = posAt(i, f, st, { x: 0, y: 0, z: 0 }), dt = s.frame_t[f] - s.frame_t[Math.max(0, f - 10)];
    $(`#${p}-v`).textContent = (dt > 0 ? Math.hypot(b.x - a.x, b.y - a.y) / dt : 0).toFixed(2) + " m/s";
    const k = Math.round(st), e = s.err[k * s.n + f]; $(`#${p}-e`).textContent = e.toFixed(2) + " m"; });
  const act = edges.filter(e => e.act <= T).length; $("#f-match").textContent = `${act} / ${edges.length}`;
  $("#f-stage").textContent = STAGE_NAMES[Math.round(st)]; $("#f-stage").className = Math.round(st) === 2 ? "hl" : "";
  $("#f-bytes").textContent = D.man.bytes ? ((bytesCurve ? upper(bytesCurve.ev, T) * bytesCurve.per : 0)).toFixed(1) + " kB" : "–";
  $$("#mlist .cl").forEach((d, k) => { const on = edges[k].act <= T; d.classList.toggle("act", on); d.querySelector("em").textContent = on ? "active" : "pending"; });
  $$("table.m tbody tr").forEach(tr => tr.classList.toggle("cur", tr.dataset.s === cur));
  $("#time").textContent = `${fmtT(T)} / ${fmtT(S.maxT)}`; $("#stagel").textContent = `stage ${st.toFixed(2)}`;
  $("#chip-mode").textContent = `REPLAY · ${S.speed}×`;
}

/* ---------- controls ---------- */
let prevT = 0;
function setSpeed(v) { S.speed = v; $("#speed").value = String(v); common.uFreshK.value = 1.2 / Math.max(1, v); $("#chip-mode").textContent = `REPLAY · ${v}×`; }
function setStageGoal(g) { S.goal = clamp(g, 0, 2); $$("#stagebtns .btn").forEach(b => b.classList.toggle("on", +b.dataset.s === Math.round(S.goal))); $("#wipes").value = S.goal; }
function setPlaying(p) { S.playing = p; $("#play").textContent = p ? "Pause" : "Play"; }
$("#play").onclick = () => { if (!S.playing && S.T >= S.maxT - .05) { S.T = 0; prevT = 0; } setPlaying(!S.playing); };
const radarOp = () => { const dim = common.uLMode.value > 1.5; O.radar.forEach(r => { const u = r.material.uniforms.uOpacity; if (u.orig === undefined) u.orig = u.value; u.value = dim ? u.orig * .25 : u.orig; }); };   // camera colours: the radar map steps back so they can be read
$("#lcmode").onchange = e => { common.uLMode.value = +e.target.value; radarOp(); };
$("#speed").onchange = e => setSpeed(+e.target.value);
$("#rt").onclick = () => { setSpeed(1); setPlaying(true); };
$$("[data-l]").forEach(el => el.onchange = () => { S.L[el.dataset.l] = el.checked ? 1 : 0; });
$("#cmode").onchange = e => { S.colour = +e.target.value; common.uMode.value = S.colour; };
$("#psize").oninput = e => { S.size = +e.target.value; common.uSize.value = S.size; };
$$("#presets .btn").forEach(b => b.onclick = () => setPreset(b.dataset.p));
$$("#stagebtns .btn").forEach(b => b.onclick = () => setStageGoal(+b.dataset.s));
$("#wipes").oninput = e => { S.goal = S.stage = +e.target.value; setStageGoal(S.goal); };
$$("#pip .tabs [data-cs]").forEach(b => b.onclick = () => { S.camSess = +b.dataset.cs; $$("#pip [data-cs]").forEach(x => x.classList.toggle("on", x === b)); camShown = ""; });
$$("#pip .tabs [data-ck]").forEach(b => b.onclick = () => { S.camKind = b.dataset.ck; $$("#pip [data-ck]").forEach(x => x.classList.toggle("on", x === b)); camShown = ""; });
$("#btn-shot").onclick = () => { renderer.render(scene, cam); canvas.toBlob(b => { const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = "consensusmap_scene.png"; document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 2000); window.__lastShotBytes = b.size; }); };
$("#btn-full").onclick = () => { try { document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen(); } catch (e) { /* refused */ } };
document.addEventListener("keydown", e => {
  if (["SELECT", "INPUT"].includes(e.target.tagName) && e.target.type !== "checkbox") return;
  if (e.code === "Space") { e.preventDefault(); $("#play").click(); }
  else if (e.code === "ArrowRight") { S.T = Math.min(S.maxT, S.T + 5); prevT = S.T; } else if (e.code === "ArrowLeft") { S.T = Math.max(0, S.T - 5); prevT = S.T; }
  const k = { Digit1: "orbit", Digit2: "top", Digit3: "chase0", Digit4: "chase1", Digit5: "free" }[e.code]; if (k) setPreset(k);
});

/* story + compare */
const STEPS = [
  { t: "One session", p: "The day session builds its radar map as it drives. Bright points are fresh; older points dim.", L: { night: 0, lidarmap: 0, scan: 0, match: 0, reftraj: 0 }, stage: 0, preset: "chase0", T: 0, speed: 8 },
  { t: "A second session, its own frame", p: "The night session sees the same place, but its odometry frame has no known relation to the day frame. The two maps overlap in a mess.", L: { night: 1, lidarmap: 0, scan: 0, match: 0 }, stage: 0, preset: "top", T: "end", speed: 8 },
  { t: "Place matches", p: "Matching places are found with a geometry-only check and no overlap labels. Each amber line joins the same place seen in both sessions.", L: { night: 1, lidarmap: 0, scan: 0, match: 1 }, stage: 0, preset: "top", T: "end", speed: 8 },
  { t: "Placement", p: "The votes of the matches fix one rigid placement of the night session into the day frame.", L: { night: 1, lidarmap: 0, scan: 0, match: 1 }, stage: 1, preset: "top", T: "end", speed: 8 },
  { t: "Drift-field fusion", p: "A smooth drift field removes the remaining drift. The match lines shrink as the two sessions meet.", L: { night: 1, lidarmap: 0, scan: 0, match: 1 }, stage: 2, preset: "top", T: "end", speed: 8 },
  { t: "Check against the reference", p: "The LiDAR reference is shown for scoring only. The error charts on the right use it; the method never does.", L: { night: 1, lidarmap: 1, scan: 0, match: 0, reftraj: 1 }, stage: 2, preset: "orbit", T: "end", speed: 8 }];
let step = 0, stepT = 0;
function applyStep(i) {
  step = clamp(i, 0, STEPS.length - 1); stepT = 0; const s = STEPS[step];
  $("#st-t").textContent = `${step + 1}. ${s.t}`; $("#st-p").textContent = s.p; setStageGoal(s.stage); setSpeed(s.speed);
  Object.entries(s.L).forEach(([k, v]) => { S.L[k] = v; const el = document.querySelector(`[data-l=${k}]`); if (el) el.checked = !!v; });
  setPreset(s.preset); S.T = s.T === "end" ? S.maxT : s.T; prevT = S.T; setPlaying(s.T !== "end");
  $("#dots").innerHTML = STEPS.map((_, j) => `<i class="${j <= step ? "on" : ""}" style="--p:${j < step ? 1 : 0}"></i>`).join("");
}
$("#st-prev").onclick = () => applyStep(step - 1); $("#st-next").onclick = () => applyStep(step + 1);
function setMode(m) {
  S.mode = m; $$("#modes button").forEach(b => b.classList.toggle("on", b.dataset.m === m));
  $("#story").style.display = m === "story" ? "block" : "none"; $("#wipe").style.display = m === "compare" ? "flex" : "none"; $("#stagebtns").style.display = m === "compare" ? "none" : "flex";
  if (m === "story") applyStep(0);
  if (m === "compare") { S.T = S.maxT; prevT = S.T; setPlaying(false); setStageGoal(S.goal); }
}
$$("#modes button").forEach(b => b.onclick = () => setMode(b.dataset.m));

/* ---------- frame loop ---------- */
function resize() { const r = canvas.getBoundingClientRect(), dpr = Math.min(2, devicePixelRatio || 1); renderer.setPixelRatio(dpr); renderer.setSize(r.width, r.height, false); cam.aspect = r.width / Math.max(1, r.height); cam.updateProjectionMatrix(); common.uPx.value = dpr; }
let last = performance.now(), fps = 60, uiAcc = 0, lastStageTraj = -1, frameCount = 0;
function frame(now) {
  const dt = Math.min(.1, (now - last) / 1000); last = now; fps += (1 / Math.max(dt, 1e-3) - fps) * .06; frameCount++;
  if (S.playing && !tlDrag) { S.T += dt * S.speed; if (S.T >= S.maxT) { S.T = S.maxT; if (S.mode !== "story") setPlaying(false); } }
  if (S.mode === "story" && S.playing === false && S.T >= S.maxT) { /* story step waits at the end of the run */ }
  if (S.mode === "story") { stepT += dt; const cur = $$("#dots i")[step]; if (cur) cur.style.setProperty("--p", clamp(stepT / 9, 0, 1)); if (stepT > 9 && step < STEPS.length - 1) applyStep(step + 1); }
  if (S.mode !== "compare") { S.stage += (S.goal - S.stage) * (1 - Math.exp(-dt * 3)); if (Math.abs(S.goal - S.stage) < .002) S.stage = S.goal; }
  const T = S.T; common.uTime.value = T; common.uStage.value = S.stage;
  if (Math.abs(S.stage - lastStageTraj) > .002) { setTraj(S.stage); lastStageTraj = S.stage; }
  const p = { x: 0, y: 0, z: 0 };
  D.sess.forEach((s, i) => {
    const on = !!S.L[LKEY[i]], f = frameIdx(i, T), t0 = s.frame_t[0];
    O.radar[i].visible = !!S.L.radar && on;
    O.radar[i].geometry.setDrawRange(0, upper(s.pts_birth, T));
    O.traj[i].visible = O.fut[i].visible = !!S.L.traj && on; O.traj[i].geometry.setDrawRange(0, f + 1);
    O.refT[i].visible = !!S.L.reftraj && on;
    posAt(i, f, S.stage, p); const v = O.veh[i]; v.position.set(p.x, p.y, p.z); v.rotation.z = headAt(i, f, S.stage); v.visible = on;
    O.fan[i].forEach(m => { m.visible = !!S.L.fov && on; });
    const si = clamp(upper(s.scans_t, T) - 1, 0, Math.max(0, s.meta.scans - 1));
    if (s.meta.scans > 0 && si !== s.scanIdx) { s.scanIdx = si; const a = O.scan[i].geometry.attributes.position; a.array.set(s.scans.subarray(si * s.meta.scan_points * 3, (si + 1) * s.meta.scan_points * 3)); a.needsUpdate = true;
      const ca = O.scan[i].geometry.attributes.aCls; if (s.scans_cls) ca.array.set(s.scans_cls.subarray(si * s.meta.scan_points, (si + 1) * s.meta.scan_points)); else ca.array.fill(0); ca.needsUpdate = true;
      const ra = O.scan[i].geometry.attributes.aRgb; if (s.scans_rgb) ra.array.set(s.scans_rgb.subarray(si * 4 * s.meta.scan_points, (si + 1) * 4 * s.meta.scan_points)); ra.needsUpdate = true; }
    O.scan[i].visible = !!S.L.scan && on && s.meta.scans > 0 && T <= s.meta.duration_s + 2;
  });
  lidarPts.visible = !!S.L.lidarmap;
  if (D.refBirth) lidarPts.geometry.setDrawRange(0, upper(D.refBirth, S.T));
  // camera frustum rides the vehicle whose camera is shown
  { const i = S.camSess, f = frameIdx(i, T); posAt(i, f, S.stage, p); frustum.position.set(p.x, p.y, p.z); frustum.rotation.z = headAt(i, f, S.stage); frustum.visible = !!S.L.cam && !!S.L[LKEY[i]]; }
  // place-match lines, and a pulse when a match becomes active while playing forward
  const arr = matchLines.geometry.attributes.position.array, pa = { x: 0, y: 0, z: 0 }, pb = { x: 0, y: 0, z: 0 };
  edges.forEach((e, k) => { const live = e.act <= T && S.L.match && S.L[LKEY[e.sa]] && S.L[LKEY[e.sb]]; posAt(e.sa, e.a, S.stage, pa); posAt(e.sb, e.b, S.stage, pb);
    arr.set(live ? [pa.x, pa.y, pa.z + 1.5, pb.x, pb.y, pb.z + 1.5] : [pa.x, pa.y, pa.z + 1.5, pa.x, pa.y, pa.z + 1.5], 6 * k);
    if (live && S.playing && e.act > prevT && e.act <= T) { const pl = pulses.find(q => !q.on); if (pl) { pl.on = true; pl.t0 = now; pl.a = [pb.x, pb.y, pb.z + 1.5]; pl.b = [pa.x, pa.y, pa.z + 1.5]; pl.m.visible = true; } } });
  matchLines.geometry.attributes.position.needsUpdate = true; matchLines.visible = !!S.L.match;
  updateBoxes(T);
  pulses.forEach(q => { if (!q.on) return; const u = (now - q.t0) / 1200; if (u >= 1) { q.on = false; q.m.visible = false; return; } q.m.position.set(q.a[0] + (q.b[0] - q.a[0]) * u, q.a[1] + (q.b[1] - q.a[1]) * u, q.a[2] + (q.b[2] - q.a[2]) * u + Math.sin(u * PI) * 6); });
  prevT = T;
  updateCam(dt); const r0 = performance.now(); renderer.render(scene, cam); S.renderMs = performance.now() - r0;
  updateCamera(); timeline();
  uiAcc += dt; if (uiAcc > .25) { uiAcc = 0; updatePanels(); errChart($("#sp-day"), 0); errChart($("#sp-night"), 1); errChart($("#sp-third"), 2); bytesChart($("#sp-bytes")); $("#chip-fps").textContent = `${fps.toFixed(0)} fps`; }
  requestAnimationFrame(frame);
}

/* ---------- start ---------- */
(async () => {
  try {
    await load(); buildScene(); resize(); new ResizeObserver(resize).observe(canvas); buildPanels(); setSpeed(D.man.boxes ? 1 : 8); setStageGoal(0);
    if (D.man.stage_labels) { document.body.classList.add("staged"); D.man.stage_labels.forEach((t, k) => { const b = $(`#stagebtns [data-s="${k}"]`); if (b) { b.textContent = t; b.style.display = t ? "" : "none"; } }); }
    if (D.sess.length > 2) { D.sess.forEach((s, i) => { const nm = s.meta.name; $(i ? `#nm-${LKEY[i]}` : "#name-day").textContent = nm; $(`#card-${LKEY[i]}`).textContent = nm; $(`#leg-${LKEY[i]}`).textContent = `${nm} radar`; $(`#err-${LKEY[i]}`).textContent = `Error over time, ${nm} (m)`; });
      $$("#pip [data-cs]").forEach((b, i) => { if (D.sess[i]) b.textContent = D.sess[i].meta.name; }); $$("#presets [data-p^=chase]").forEach((b, i) => { if (D.sess[i]) b.textContent = `Chase ${D.sess[i].meta.name}`; }); }
    if (D.man.badge) $("#badge").textContent = D.man.badge;
    if (D.man.error_note) $("#err-note").textContent = D.man.error_note;
    if (D.man.default_colour != null) { $("#cmode").value = String(D.man.default_colour); $("#cmode").dispatchEvent(new Event("change")); }
    if (D.man.boxes) { S.L.box = 1; S.L.cam = 1; }
    S.T = 0; updatePanels(); $("#loading").style.display = "none"; S.ready = true; requestAnimationFrame(frame);
    loadCameras().then(() => { camShown = ""; });
  } catch (e) { const l = $("#loading"); l.classList.add("err"); $("#load-msg").textContent = "Could not load the scene: " + e.message; console.error(e); }
})();
window.__viewer = { S, D, ctl: () => ctl, O, common, frameIdx, setT: t => { S.T = clamp(t, 0, S.maxT); prevT = S.T; }, fps: () => fps, edges: () => edges, canvas,
                    objs: () => ({ lidarPts, matchLines, frustum, pulses, camCv }), steps: () => STEPS.length };
})();
