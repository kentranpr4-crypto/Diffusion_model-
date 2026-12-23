// RareSim lab: replays MuJoCo rollouts of diffusion-generated scenarios in 3D (z up, metres).
// All motion comes from replays.json. Robot shell, room, bench and trolleys are visual skins around the physics shapes.
{
const T = THREE, $ = id => document.getElementById(id);
T.Object3D.DefaultUp.set(0, 0, 1);
const EV = {
  object_slip: ['Slip', 'The surface turns slippery and something pulls on the object'],
  moving_obstacle: ['Moving obstacle', 'Trolleys cross the robot\u2019s path'],
  perception_degradation: ['Poor sensing', 'The camera is noisy, drops frames and is misaligned'],
  slip_and_perception: ['Slip + poor sensing', 'Both at once']
};
const RUNS = { baseline: ['Scripted controller', '#2463eb'], ppo: ['Learned policy (PPO)', '#00897b'] };
const WHY = { success: 'Success', grasp_failed: 'Failed: not holding the object at the end', object_dropped: 'Failed: object dropped',
  collision_obstacle: 'Failed: hit an obstacle', timeout: 'Failed: out of time' };
const GEOM = { 1: ['box', .035, .02, .04], 2: ['cyl', .03, .05], 3: ['sph', .035], 4: ['box', .06, .06, .06], 5: ['cyl', .025, .08] };
const NAMES = ['', 'block', 'can', 'ball', 'box', 'bottle'];
const DENOISE = 4.2, SETTLE = .7, ORANGE = '#ff5a1f';
const lerp = (a, b, k) => a + (b - a) * k, clamp = (v, a, b) => Math.min(b, Math.max(a, v));

// ---------------------------------------------------------------- renderer
let gl;
try { gl = new T.WebGLRenderer({ canvas: $('view'), antialias: !window.labNoAA, preserveDrawingBuffer: true }); }
catch (e) { $('msg').textContent = 'This browser has no WebGL, so the 3D lab cannot be drawn.'; throw e; }
gl.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
gl.outputEncoding = T.sRGBEncoding; gl.toneMapping = T.ACESFilmicToneMapping; gl.toneMappingExposure = .82;
gl.physicallyCorrectLights = true; gl.shadowMap.enabled = true; gl.shadowMap.type = T.PCFSoftShadowMap;
const scene = new T.Scene(); scene.background = new T.Color('#c9ced2');
const cam = new T.PerspectiveCamera(36, 1, .02, 60);
const orbit = new T.OrbitControls(cam, $('view'));
orbit.enableDamping = true; orbit.dampingFactor = .09; orbit.maxPolarAngle = 1.53; orbit.minDistance = .35; orbit.maxDistance = 11;

{ // image-based light: a small studio rendered once into an environment map
  const s = new T.Scene(), add = (w, d, h, x, y, z, c, i) => {
    const m = new T.Mesh(new T.BoxGeometry(w, d, h), new T.MeshBasicMaterial({ color: new T.Color(c).multiplyScalar(i), side: T.DoubleSide }));
    m.position.set(x, y, z); s.add(m); };
  add(12, 12, 6, 0, 0, 1.5, '#aab0b5', .36); add(12, 12, .1, 0, 0, -1.4, '#77797a', .3);
  for (const x of [-3, 0, 3]) add(.9, 7, .1, x, 0, 4.2, '#fff', 10);
  add(.1, 5, 2, -5.8, 0, 2, '#dcecff', 5);
  const p = new T.PMREMGenerator(gl); scene.environment = p.fromScene(s, .03).texture;
}
const sun = new T.DirectionalLight('#fff1dc', 3.6); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
sun.shadow.bias = -.0004; sun.shadow.normalBias = .012; sun.shadow.radius = 5; scene.add(sun, sun.target);

// ---------------------------------------------------------------- helpers
const mats = {};
const mat = (c, rough = .6, metal = 0, o = {}) => mats[c + rough + metal + JSON.stringify(o)] ||= new T.MeshStandardMaterial({ color: c, roughness: rough, metalness: metal, ...o });
const put = (g, geo, m, x = 0, y = 0, z = 0, shadow = true) => { const e = new T.Mesh(geo, m); e.position.set(x, y, z); e.castShadow = shadow; e.receiveShadow = true; g.add(e); return e; };
const box = (g, w, d, h, m, x, y, z, s) => put(g, new T.BoxGeometry(w, d, h), m, x, y, z, s);
const cylG = (r, h, r2 = r, n = 40) => new T.CylinderGeometry(r2, r, h, n).rotateX(Math.PI / 2);
const cyl = (g, r, h, m, x, y, z, r2) => put(g, cylG(r, h, r2), m, x, y, z);
const cylY = (g, r, h, m, x, y, z) => put(g, new T.CylinderGeometry(r, r, h, 32), m, x, y, z);
function rboxG(w, d, h, r = .02, b = .008) { // rounded box, centred
  const x = w / 2 - b, y = d / 2 - b, s = new T.Shape(); r = Math.min(r, x, y);
  s.moveTo(-x + r, -y); s.lineTo(x - r, -y); s.absarc(x - r, -y + r, r, -Math.PI / 2, 0); s.lineTo(x, y - r); s.absarc(x - r, y - r, r, 0, Math.PI / 2);
  s.lineTo(-x + r, y); s.absarc(-x + r, y - r, r, Math.PI / 2, Math.PI); s.lineTo(-x, -y + r); s.absarc(-x + r, -y + r, r, Math.PI, 1.5 * Math.PI);
  return new T.ExtrudeGeometry(s, { depth: h - 2 * b, bevelEnabled: true, bevelSize: b, bevelThickness: b, bevelSegments: 3, curveSegments: 10 }).translate(0, 0, -h / 2 + b);
}
const rbox = (g, w, d, h, m, x, y, z, r, b) => put(g, rboxG(w, d, h, r, b), m, x, y, z);
function tex(w, h, draw, rx, ry) {
  const c = document.createElement('canvas'); c.width = w; c.height = h; draw(c.getContext('2d'), w, h);
  const t = new T.CanvasTexture(c); t.encoding = T.sRGBEncoding; t.anisotropy = 8;
  t.wrapS = t.wrapT = T.RepeatWrapping; if (rx) t.repeat.set(rx, ry || rx); return t;
}
let seed = 1; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647;
const speck = (c, w, h, n, cols) => { for (let i = 0; i < n; i++) { c.fillStyle = cols[i % cols.length]; const r = .4 + rnd() * 1.3; c.fillRect(rnd() * w, rnd() * h, r, r); } };

function label(size = .05) { // screen-size sprite whose text can change
  const c = document.createElement('canvas'); c.width = 640; c.height = 96;
  const t = new T.CanvasTexture(c); t.encoding = T.sRGBEncoding;
  const s = new T.Sprite(new T.SpriteMaterial({ map: t, depthTest: false, transparent: true, sizeAttenuation: false, toneMapped: false }));
  s.scale.set(size * 640 / 96, size, 1); s.renderOrder = 20; let last = null;
  s.say = (txt, bg = '#14171a') => {
    if (txt + bg === last) return; last = txt + bg; const x = c.getContext('2d'); x.clearRect(0, 0, 640, 96);
    if (txt) { x.font = '600 50px Barlow, "Segoe UI", Arial, sans-serif'; const w = Math.min(632, x.measureText(txt).width + 44);
      x.fillStyle = bg; x.beginPath(); x.roundRect(320 - w / 2, 8, w, 80, 16); x.fill(); x.fillStyle = '#fff'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText(txt, 320, 51, 600); }
    t.needsUpdate = true; };
  return s;
}
function arrow(color, r = .007) {
  const g = new T.Group(), m = new T.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: .45, roughness: .5 }), a = new T.Mesh(cylG(r, 1, r, 16), m), b = new T.Mesh(cylG(r * 2.8, r * 7, 0, 24), m);
  g.add(a, b); const z = new T.Vector3(0, 0, 1), v = new T.Vector3();
  g.aim = (x, y, zz, dx, dy, dz) => { v.set(dx, dy, dz); const l = v.length(); g.visible = l > .012; if (!g.visible) return;
    g.position.set(x, y, zz); g.quaternion.setFromUnitVectors(z, v.normalize()); const s = Math.max(.002, l - r * 7);
    a.scale.z = s; a.position.z = s / 2; b.position.z = s + r * 3.5; };
  return g;
}
function trail(color, n, width = .006) { // ribbon-like tube rebuilt from points
  const m = new T.Mesh(new T.BufferGeometry(), new T.MeshBasicMaterial({ color, transparent: true, opacity: .75, toneMapped: false }));
  m.build = pts => { m.pts = pts; m.geometry.dispose(); m.ok = pts.length > 1 && pts[0].distanceTo(pts[pts.length - 1]) + pts[0].distanceTo(pts[pts.length >> 1]) > .02;
    if (m.ok) { m.seg = Math.min(240, pts.length); m.geometry = new T.TubeGeometry(new T.CatmullRomCurve3(pts), m.seg, width, 6); } };
  m.upTo = k => { m.visible = !!m.ok && k > .01; if (m.visible) m.geometry.setDrawRange(0, Math.floor(m.seg * clamp(k, 0, 1)) * 36); };
  return m;
}

// ---------------------------------------------------------------- textures and shared materials
const floorT = tex(1024, 1024, (c, w, h) => { c.fillStyle = '#949b9d'; c.fillRect(0, 0, w, h); speck(c, w, h, 15000, ['#868d8f', '#a5abac', '#767d80', '#b3b7b6']);
  c.strokeStyle = '#6d7476'; c.lineWidth = 4; c.strokeRect(0, 0, w, h); c.beginPath(); c.moveTo(w / 2, 0); c.lineTo(w / 2, h); c.moveTo(0, h / 2); c.lineTo(w, h / 2); c.stroke(); });
const plateT = tex(256, 256, (c, w, h) => { c.fillStyle = '#7d8488'; c.fillRect(0, 0, w, h); speck(c, w, h, 900, ['#767d81', '#858c90']);
  c.strokeStyle = '#6d7478'; c.lineWidth = 1; for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { c.fillStyle = '#2b2f32'; c.beginPath(); c.arc(32 + i * 64, 32 + j * 64, 7, 0, 7); c.fill(); c.beginPath(); c.arc(32 + i * 64, 32 + j * 64, 10, 0, 7); c.stroke(); } });
const tapeT = tex(128, 32, (c, w, h) => { c.fillStyle = '#f2b705'; c.fillRect(0, 0, w, h); c.fillStyle = '#1b1d1f'; for (let x = -32; x < w; x += 64) { c.beginPath(); c.moveTo(x, h); c.lineTo(x + 32, h); c.lineTo(x + 64, 0); c.lineTo(x + 32, 0); c.fill(); } });
const cardT = tex(256, 256, (c, w, h) => { c.fillStyle = '#b98a58'; c.fillRect(0, 0, w, h); speck(c, w, h, 2500, ['#a97c4c', '#c79a68']); c.fillStyle = '#d9c7a2'; c.fillRect(0, 108, w, 40);
  c.fillStyle = '#f4f2ec'; c.fillRect(150, 170, 84, 58); c.fillStyle = '#23272a'; for (let i = 0; i < 16; i++) c.fillRect(158 + i * 4.4, 178, 1 + (i * 7 % 3), 26); c.fillRect(158, 212, 60, 5); });
const canT = tex(512, 256, (c, w, h) => { c.fillStyle = '#c8322b'; c.fillRect(0, 0, w, h); c.fillStyle = '#f6f3ea'; c.fillRect(0, 74, w, 108); c.fillStyle = '#c8322b'; c.font = '700 62px "Barlow Semi Condensed", Arial'; c.textAlign = 'center'; c.fillText('SAMPLE', 128, 150); c.fillText('SAMPLE', 384, 150);
  c.fillStyle = '#23272a'; c.fillRect(0, 70, w, 4); c.fillRect(0, 182, w, 4); });
const ballT = tex(512, 256, (c, w, h) => { c.fillStyle = '#e7a615'; c.fillRect(0, 0, w, h); c.fillStyle = '#1f6fb5'; c.fillRect(0, 96, w, 64); c.fillStyle = '#fff'; c.fillRect(0, 90, w, 6); c.fillRect(0, 160, w, 6); for (let i = 0; i < 4; i++) c.fillRect(i * 128, 0, 6, h); });
const labelT = tex(256, 256, (c, w, h) => { c.fillStyle = '#f7f6f1'; c.fillRect(0, 0, w, h); c.fillStyle = '#23272a'; c.font = '700 44px Arial'; c.fillText('REAGENT', 24, 78); c.font = '30px Arial'; c.fillText('500 ml', 24, 122); c.fillStyle = '#ff5a1f'; c.fillRect(24, 150, 200, 14); c.fillRect(24, 178, 130, 10); });
const alu = mat('#c3c8cb', .32, .9), steel = mat('#8b9297', .38, .85), dark = mat('#25292c', .55, .25), rubber = mat('#17191b', .92), shell = mat('#f3f4f2', .3, .02), shade = mat('#d5d9da', .5), glass = mat('#0c1114', .08, .4);

// ---------------------------------------------------------------- room
const room = new T.Group(); scene.add(room); let walls = [], tableSkin, tablePhys;
const facing = (w, h) => new T.PlaneGeometry(w, h).rotateX(Math.PI / 2).rotateZ(Math.PI); // upright plane that looks along +y
function rack(g, x, y, w, d) {
  for (const i of [-1, 1]) for (const j of [-1, 1]) box(g, .035, .035, 1.75, mat('#2f5d8a', .5, .3), x + i * w / 2, y + j * d / 2, .875);
  for (const z of [.18, .72, 1.26, 1.72]) box(g, w + .04, d + .04, .03, steel, x, y, z);
  const cols = ['#b98a58', '#4f7f9f', '#d5d9da', '#c8703a'];
  for (const z of [.195, .735, 1.275]) { let p = -Math.max(w, d) / 2 + .12, k = 0; while (p < Math.max(w, d) / 2 - .12) { const s = .16 + rnd() * .12, hh = .16 + rnd() * .2, m = k % 2 ? mat(cols[(k + z * 10 | 0) % 4], .7) : mat('#fff', .8, 0, { map: cardT });
    w > d ? box(g, s, d * .8, hh, m, x + p + s / 2 - .06, y, z + hh / 2) : box(g, w * .8, s, hh, m, x, y + p + s / 2 - .06, z + hh / 2); p += s + .05; k++; } }
}
function desk(g, x, y, s) { // workstation against a wall at +y (s = 1) or -y (s = -1)
  box(g, 1.3, .6, .035, mat('#e9e6df', .5), x, y, .74); for (const i of [-.6, .6]) box(g, .04, .5, .72, steel, x + i, y, .36);
  for (const i of [-.3, .3]) { box(g, .54, .025, .32, dark, x + i, y + s * .12, 1.03); const c = tex(256, 160, (q, w, h) => { q.fillStyle = '#10202a'; q.fillRect(0, 0, w, h); q.lineWidth = 3; for (let k = 0; k < 3; k++) { q.strokeStyle = ['#ff8a4c', '#59c1b0', '#7fa8ff'][k]; q.beginPath(); for (let u = 0; u < w; u += 8) q.lineTo(u, 40 + k * 40 + Math.sin(u / (14 + k * 9) + k + i * 9) * 14); q.stroke(); } });
    put(g, new T.PlaneGeometry(.5, .28).rotateX(Math.PI / 2).rotateZ(s > 0 ? 0 : Math.PI), new T.MeshBasicMaterial({ map: c }), x + i, y + s * .105, 1.03, false); box(g, .04, .04, .13, dark, x + i, y + s * .14, .82); }
  box(g, .42, .14, .02, dark, x, y - s * .12, .77);
}
function buildRoom(rec) {
  room.traverse(o => o.geometry && o.geometry.dispose()); room.clear(); walls = []; seed = 7;
  const nav = rec.task === 'navigate', goal = rec.env.goal_distance, X0 = nav ? -1.5 : -1.7, X1 = nav ? goal + 1.7 : 2.7, Y = nav ? 3.1 : 2.3, H = 2.5, cx = (X0 + X1) / 2, L = X1 - X0;
  const ft = floorT.clone(); ft.needsUpdate = true; ft.repeat.set(L / 1.2, 2 * Y / 1.2);
  put(room, new T.PlaneGeometry(L, 2 * Y), new T.MeshStandardMaterial({ map: ft, roughness: .42, metalness: .04 }), cx, 0, 0, false);
  put(room, new T.PlaneGeometry(40, 40), mat('#aeb4b7', .95), cx, 0, -.012, false);
  const wm = mat('#dfe2e1', .9), band = mat('#5c7f92', .7), skirt = mat('#3b4145', .7);
  const wall = (len, px, py, rot, deco) => { const g = new T.Group(); g.position.set(px, py, 0); g.rotation.z = rot; // local: +y points into the room
    const pl = (w, h, m, x, z, y) => { return put(g, facing(w, h), m, x, y, z, false); };
    pl(len, H, wm, 0, H / 2, 0); pl(len, .34, band, 0, 1.02, .003); pl(len, .1, skirt, 0, .05, .006); room.add(g);
    g.normal = new T.Vector3(-Math.sin(rot), Math.cos(rot), 0); deco && deco(g); walls.push(g); };
  const windowAt = (g, x, w) => { box(g, w + .12, .07, 1.02, mat('#fafafa', .5), x, .02, 1.72); put(g, facing(w, .9), new T.MeshBasicMaterial({ map: tex(256, 160, (c, W, h) => { const q = c.createLinearGradient(0, 0, 0, h); q.addColorStop(0, '#bfe0f5'); q.addColorStop(.62, '#eef7fb'); q.addColorStop(.63, '#9db59a'); q.addColorStop(1, '#7f9d80'); c.fillStyle = q; c.fillRect(0, 0, W, h); }) }), x, .06, 1.72, false); box(g, .035, .09, .92, mat('#fafafa', .5), x, .03, 1.72); };
  const door = (g, x) => { box(g, 1.0, .06, 2.1, mat('#4b5358', .6), x, .02, 1.05); box(g, .9, .08, 2.02, mat('#c9d3d8', .55), x, .03, 1.02); box(g, .22, .1, .5, glass, x + .2, .03, 1.5); box(g, .14, .13, .025, alu, x - .34, .05, 1.0); };
  const board = (g, x) => { box(g, 1.5, .05, .86, alu, x, .02, 1.55); put(g, facing(1.42, .78), new T.MeshStandardMaterial({ roughness: .3, map: tex(720, 400, (c, w, h) => { c.fillStyle = '#fbfcfb'; c.fillRect(0, 0, w, h); c.fillStyle = '#23272a'; c.font = '700 58px "Barlow Semi Condensed", Arial'; c.fillText('RareSim lab', 40, 80); c.font = '34px Barlow, Arial'; c.fillStyle = '#2463eb'; c.fillText('noise  \u2192  scene  \u2192  physics', 40, 142); c.strokeStyle = '#ff5a1f'; c.lineWidth = 6; c.beginPath(); for (let i = 0; i < 90; i++) c.lineTo(40 + i * 7, 280 + Math.sin(i * 1.9) * 80 * Math.exp(-i / 26)); c.stroke(); c.strokeStyle = '#23272a'; c.lineWidth = 3; c.strokeRect(40, 180, 640, 190); }) }), x, .05, 1.55, false); };
  wall(L, cx, -Y, 0, g => { windowAt(g, -L / 4, 1.5); windowAt(g, L / 4, 1.5); if (!nav) desk(g, .1, .42, -1); else rack(g, 0, .3, 1.3, .42); });
  wall(L, cx, Y, Math.PI, g => { board(g, nav ? .3 : .2); rack(g, -L / 2 + .95, .3, 1.35, .42); nav ? door(g, L / 2 - 1) : desk(g, L / 2 - 1, .42, -1); });
  wall(2 * Y, X0, 0, -Math.PI / 2, g => { door(g, 1.1); rack(g, -1.1, .3, 1.2, .42); });
  wall(2 * Y, X1, 0, Math.PI / 2, g => { windowAt(g, 0, 1.7); box(g, .5, .45, 1.6, dark, 1.7, .26, .8); for (let i = 0; i < 7; i++) box(g, .42, .02, .12, mat(i % 3 ? '#3c4246' : '#2c6d66', .4, .3), 1.7, .49, .25 + i * .2); });
  const strip = (w, d, x, y, along) => { const t = tapeT.clone(); t.needsUpdate = true; t.repeat.set(along / .22, 1); const g = new T.PlaneGeometry(along, .055); if (d > w) g.rotateZ(Math.PI / 2); put(room, g, new T.MeshStandardMaterial({ map: t, roughness: .6 }), x, y, .002, false); };
  tableSkin = new T.Group(); tablePhys = new T.Group(); room.add(tableSkin, tablePhys);
  if (!nav) {
    strip(2, 0, .45, -1.05, 2.3); strip(2, 0, .45, 1.05, 2.3); strip(0, 2, -.7, 0, 2.1); strip(0, 2, 1.6, 0, 2.1);
    const g = tableSkin; rbox(g, .66, 1.06, .40, mat('#dfe3e4', .55), .85, 0, .245, .012, .004); box(g, .6, 1.0, .05, dark, .85, 0, .025);
    for (const s of [-.35, 0, .35]) { box(g, .012, .33, .17, mat('#eef0f0', .45), .517, s, .345); box(g, .012, .33, .17, mat('#eef0f0', .45), .517, s, .16); for (const z of [.4, .215]) box(g, .02, .12, .012, steel, .505, s, z); }
    const pt = plateT.clone(); pt.needsUpdate = true; pt.repeat.set(7, 11);
    rbox(g, .7, 1.1, .055, mat('#6b7276', .4, .6), .85, 0, .4715, .008, .003); put(g, new T.PlaneGeometry(.685, 1.085), new T.MeshStandardMaterial({ map: pt, roughness: .42, metalness: .55 }), .85, 0, .4995, false);
    const e = new T.BoxGeometry(.7, 1.1, .5); put(tablePhys, e, mat('#c9b48f', .9), .85, 0, .25);
  } else {
    strip(2, 0, goal / 2, -.72, goal + 1.4); strip(2, 0, goal / 2, .72, goal + 1.4);
    const pad = (x, c, txt) => { put(room, new T.CircleGeometry(.3, 64), new T.MeshStandardMaterial({ roughness: .55, map: tex(256, 256, (q, w, h) => { q.fillStyle = c; q.fillRect(0, 0, w, h); q.strokeStyle = '#fff'; q.lineWidth = 12; q.beginPath(); q.arc(128, 128, 108, 0, 7); q.stroke(); q.fillStyle = '#fff'; q.font = '700 52px Arial'; q.textAlign = 'center'; q.textBaseline = 'middle'; q.fillText(txt, 128, 132); }) }), x, 0, .004, false); };
    pad(0, '#5f686d', 'START'); pad(goal, '#1d8a4e', 'GOAL');
    for (let x = .8; x < goal - .5; x += .7) { const s = new T.Shape(); s.moveTo(-.1, -.09); s.lineTo(0, -.09); s.lineTo(.1, 0); s.lineTo(0, .09); s.lineTo(-.1, .09); s.lineTo(0, 0); put(room, new T.ShapeGeometry(s), mat('#eef0ee', .7), x, 0, .003, false); }
  }
  sun.position.set(cx - 1.4, -2.6, 4.6); sun.target.position.set(nav ? goal / 2 : .6, 0, nav ? 0 : .4);
  const c = sun.shadow.camera, r = nav ? 3.9 : 2.1; Object.assign(c, { left: -r, right: r, top: r, bottom: -r, near: .5, far: 11 }); c.updateProjectionMatrix();
}

// ---------------------------------------------------------------- robot: base x y yaw, reach, lift, two fingers (all real joint values)
function makeRobot(color) {
  const g = new T.Group(), up = new T.Group(), hand = new T.Group(), glow = new T.MeshBasicMaterial({ color, toneMapped: false }); g.add(up);
  rbox(g, .38, .38, .07, dark, 0, 0, .135, .05, .008); rbox(g, .4, .4, .21, shell, 0, 0, .27, .07, .02); rbox(g, .404, .404, .014, glow, 0, 0, .222, .07, .003);
  rbox(g, .34, .34, .03, shade, 0, 0, .387, .05, .006); box(g, .012, .2, .075, glass, .199, 0, .3); box(g, .02, .24, .03, rubber, .196, 0, .155);
  const wheels = [-1, 1].map(s => { const w = new T.Group(); w.position.set(0, s * .172, .08); cylY(w, .08, .045, rubber, 0, 0, 0); cylY(w, .045, .05, alu, 0, 0, 0); for (let i = 0; i < 5; i++) { const a = i * 1.2566; cylY(w, .008, .054, dark, .028 * Math.cos(a), 0, .028 * Math.sin(a)); } g.add(w); return w; });
  for (const x of [-.14, .14]) for (const y of [-.1, .1]) cylY(g, .035, .025, rubber, x, y, .035);
  cyl(g, .045, .03, dark, .12, 0, .416); cyl(g, .04, .028, glass, .12, 0, .444); cyl(g, .045, .008, dark, .12, 0, .461);
  cyl(g, .024, .02, mat('#f2b705', .5), -.13, .12, .41); cyl(g, .017, .018, mat('#d2201f', .4), -.13, .12, .428);
  rbox(g, .075, .11, .86, alu, -.07, 0, .83, .008, .003); for (const y of [-.034, .034]) box(g, .006, .012, .8, dark, -.031, y, .84); box(g, .03, .05, .8, dark, -.118, 0, .82);
  rbox(g, .09, .13, .03, dark, -.07, 0, 1.27, .015, .004); rbox(g, .08, .2, .075, shell, -.045, 0, 1.325, .03, .01); box(g, .006, .17, .045, glass, -.004, 0, 1.325); const eyes = [-.055, .055].map(y => { const e = put(g, new T.CylinderGeometry(.014, .014, .012, 24).rotateZ(Math.PI / 2), new T.MeshBasicMaterial({ color: '#cfe8ff', toneMapped: false }), .001, y, 1.325, false); return e; });
  rbox(up, .1, .15, .12, dark, -.055, 0, 0, .012, .004); rbox(up, .3, .07, .07, shell, .06, 0, 0, .012, .004);
  const mid = rbox(up, .32, .052, .052, alu, 0, 0, 0, .008, .003), inn = rbox(up, .3, .036, .036, steel, 0, 0, 0, .006, .002); up.add(hand);
  cyl(hand, .03, .06, dark, 0, 0, 0); cyl(hand, .034, .012, glow, 0, 0, -.034); cyl(hand, .019, .1, alu, 0, 0, -.085); rbox(hand, .042, .182, .09, dark, 0, 0, -.2, .008, .004); rbox(hand, .046, .1, .03, shell, 0, 0, -.146, .008, .003); box(hand, .01, .17, .018, steel, .024, 0, -.18); box(hand, .01, .17, .018, steel, .024, 0, -.222);
  const fingers = [1, -1].map(s => { const f = new T.Group(); hand.add(f); rbox(f, .034, .02, .066, shade, .03, s * .004, -.2, .004, .002); rbox(f, .062, .008, .09, alu, .075, s * .003, -.2, .004, .002); box(f, .06, .004, .088, rubber, .075, -s * .004, -.2); for (const z of [-.03, -.01, .01, .03]) box(f, .06, .0014, .004, dark, .075, -s * .0064, -.2 + z); return f; });
  let dist = 0, px = null;
  g.set = r => { g.position.set(r[0], r[1], 0); g.rotation.z = r[2]; const xw = .225 + r[3]; up.position.z = .76 + r[4]; hand.position.x = xw; inn.position.x = xw - .15; mid.position.x = .2 + r[3] * .527 - .16; fingers[0].position.y = .075 - r[5]; fingers[1].position.y = -.075 + r[6];
    if (px !== null && Math.abs(r[0] - px) < .5) dist += r[0] - px; px = r[0]; wheels.forEach(w => w.rotation.y = dist / .08); };
  g.eyes = on => eyes.forEach(e => e.material.color.set(on ? '#cfe8ff' : '#7a1d12'));
  return g;
}
function makeObject(id) { // fits inside its collision shape
  const g = new T.Group(), k = GEOM[id];
  if (id === 1) { rbox(g, .07, .04, .08, mat('#2a7f86', .45), 0, 0, 0, .006, .003); box(g, .0702, .0404, .014, mat('#f4f3ee', .5), 0, 0, .012); }
  if (id === 2) { const m = new T.MeshStandardMaterial({ map: canT, roughness: .35, metalness: .35 }); put(g, new T.CylinderGeometry(.0298, .0298, .092, 48, 1, true).rotateX(Math.PI / 2), m); for (const s of [-1, 1]) { cyl(g, .0298, .004, alu, 0, 0, s * .048); cyl(g, .026, .0045, steel, 0, 0, s * .0476); } }
  if (id === 3) put(g, new T.SphereGeometry(.035, 48, 32).rotateX(Math.PI / 2), new T.MeshStandardMaterial({ map: ballT, roughness: .55 }));
  if (id === 4) put(g, new T.BoxGeometry(.12, .12, .12), new T.MeshStandardMaterial({ map: cardT, roughness: .85 }));
  if (id === 5) { const p = [[0, -.08], [.0235, -.08], [.025, -.076], [.025, .02], [.022, .036], [.0125, .05], [.0115, .06], [0, .06]].map(a => new T.Vector2(...a)); put(g, new T.LatheGeometry(p, 48).rotateX(Math.PI / 2), mat('#7a3b12', .12, .05, { transparent: true, opacity: .93 })); cyl(g, .0142, .021, mat('#1c1f21', .5), 0, 0, .069); put(g, new T.CylinderGeometry(.0253, .0253, .06, 48, 1, true, -1.7, 3.4).rotateX(Math.PI / 2), new T.MeshStandardMaterial({ map: labelT, roughness: .7 }), 0, 0, -.026); }
  return g;
}
const physG = id => { const k = GEOM[id]; return k[0] === 'box' ? new T.BoxGeometry(2 * k[1], 2 * k[2], 2 * k[3]) : k[0] === 'cyl' ? cylG(k[1], 2 * k[2]) : new T.SphereGeometry(k[1], 32, 20); };
function solid(geo, color) { const g = new T.Group(); put(g, geo, mat(color, .85)); g.add(new T.LineSegments(new T.EdgesGeometry(geo, 25), new T.LineBasicMaterial({ color: '#14171a' }))); return g; }
function makeTrolley() { // drawn for half size 0.3, scaled in x and y to the generated size; 0.8 m tall like its collision box
  const g = new T.Group(), fr = mat('#d8432b', .45, .2);
  for (const x of [-.27, .27]) for (const y of [-.27, .27]) { cyl(g, .014, .68, fr, x, y, .44); cylY(g, .04, .028, rubber, x, y, .042); box(g, .03, .04, .04, steel, x, y, .085); }
  for (const z of [.13, .43, .74]) { rbox(g, .58, .58, .022, alu, 0, 0, z, .03, .004); for (const s of [-1, 1]) { box(g, .56, .008, .03, fr, 0, s * .286, z + .02); box(g, .008, .56, .03, fr, s * .286, 0, z + .02); } }
  const cb = new T.MeshStandardMaterial({ map: cardT, roughness: .85 }); box(g, .24, .2, .18, cb, -.12, .1, .235); box(g, .2, .26, .13, mat('#4f7f9f', .6), .14, -.08, .21); box(g, .3, .22, .2, cb, .08, .1, .545); box(g, .16, .16, .13, mat('#e9e6df', .6), -.16, -.12, .51);
  return g;
}

// ---------------------------------------------------------------- new events of worldmodel/rare_events.py: person, sliding door, wet floor
const pick = (a, n) => a[n % a.length];
function makePerson(look) { // 1.70 m tall, faces +x; walk(phase, amount 0..1, heading)
  const g = new T.Group(), n = look, suit = mat(pick(['#12645a', '#1d4778', '#442c69', '#701a26', '#22404e'], n), .85), skin = mat(pick(['#dca27c', '#b9784f', '#7d4a2b', '#4b2a18'], n >> 3), .7), hair = mat(pick(['#120f0e', '#2c190d', '#5e4120', '#3a3a3d'], n >> 5), .8), shoe = mat('#f1f1ee', .6), white = mat('#f4f5f3', .8), coat = (n >> 7) % 2 === 0, top = coat ? white : suit;
  const cap = (q, rad, len, m, x, y, z) => put(q, new T.CapsuleGeometry(rad, len, 6, 14).rotateX(Math.PI / 2), m, x, y, z), body = new T.Group(); g.add(body);
  const trunk = put(body, new T.CapsuleGeometry(.125, .3, 8, 20).rotateX(Math.PI / 2), top, 0, 0, 1.16); trunk.scale.set(.82, 1.28, 1);
  if (coat) { const s = put(body, new T.CylinderGeometry(.15, .185, .42, 24, 1, true).rotateX(Math.PI / 2), coatM, 0, 0, .84); s.scale.set(.85, 1.15, 1); }
  else { const s = put(body, new T.SphereGeometry(.15, 20, 14), suit, 0, 0, .94); s.scale.set(.85, 1.1, .8); }
  cyl(body, .045, .1, skin, 0, 0, 1.44); const head = put(body, new T.SphereGeometry(.1, 28, 20), skin, .012, 0, 1.575); head.scale.set(.95, .82, 1.16); const hr = put(body, new T.SphereGeometry(.106, 28, 16, 0, 7, 0, 1.75).rotateX(Math.PI / 2), hair, -.012, 0, 1.597); hr.scale.set(1, .87, 1.08);
  if ((n >> 9) % 2) put(body, new T.SphereGeometry(.045, 16, 12), hair, -.115, 0, 1.61);
  for (const y of [-.03, .03]) put(body, new T.SphereGeometry(.011, 8, 6), mat('#1a1a1a', .4), .099, y, 1.585, false);
  box(body, .012, .055, .075, white, coat ? .112 : .11, .075, 1.2);
  const limb = (y, z, a, b, ra, rb, m1, m2, end) => { const p = new T.Group(), k = new T.Group(); p.position.set(0, y, z); body.add(p); cap(p, ra, a - 2 * ra, m1, 0, 0, -a / 2); k.position.z = -a; p.add(k); cap(k, rb, b - 2 * rb, m2, 0, 0, -b / 2); end(k, b); return [p, k]; };
  const legs = [-1, 1].map(q => limb(q * .085, .9, .42, .43, .072, .052, suit, suit, (k, b) => rbox(k, .24, .085, .07, shoe, .045, 0, -b - .012, .03, .01)));
  const arms = [-1, 1].map(q => limb(q * .195, 1.36, .28, .26, .044, .036, top, coat ? white : skin, (k, b) => put(k, new T.SphereGeometry(.042, 14, 10), skin, 0, 0, -b - .02)));
  g.walk = (ph, amt, yaw) => { g.rotation.z = yaw; body.position.z = -.012 - .018 * amt * (1 - Math.cos(2 * ph)) / 2;
    legs.forEach(([p, k], i) => { const f = ph + i * Math.PI; p.rotation.y = -.46 * amt * Math.sin(f); k.rotation.y = amt * (.12 + .75 * Math.max(0, Math.cos(f)) ** 1.5); });
    arms.forEach(([p, k], i) => { const f = ph + (1 - i) * Math.PI; p.rotation.y = -.42 * amt * Math.sin(f); p.rotation.x = (i ? -1 : 1) * -.07; k.rotation.y = -.18 - .3 * amt; }); };
  g.walk(0, 0, 0); return g;
}
const paneM = mat('#cfe6ea', .06, .1, { transparent: true, opacity: .26, depthWrite: false }), stripeM = mat('#ff5a1f', .5), coatM = mat('#f4f5f3', .8, 0, { side: T.DoubleSide }), puddleM = mat('#1f3a48', .08, 0, { transparent: true, opacity: .62, envMapIntensity: .55, depthWrite: false });
const signM = new T.MeshStandardMaterial({ roughness: .5, map: tex(128, 256, (c, W, h) => { c.fillStyle = '#f5c400'; c.fillRect(0, 0, W, h); c.strokeStyle = c.fillStyle = '#17191b'; c.lineWidth = 9; c.beginPath(); c.moveTo(64, 34); c.lineTo(116, 128); c.lineTo(12, 128); c.closePath(); c.stroke(); c.font = '700 66px Arial'; c.textAlign = 'center'; c.fillText('!', 64, 118); c.font = '700 34px Arial'; c.fillText('WET', 64, 178); c.fillText('FLOOR', 64, 214); }) });
function pane(w) { // glass panel 1.10 m high, w wide along y, centred at x = y = 0
  const g = new T.Group(), H = 1.1; put(g, new T.BoxGeometry(.016, w - .06, H - .1), paneM, 0, 0, H / 2, false);
  for (const s of [-1, 1]) box(g, .05, .035, H, alu, 0, s * (w / 2 - .0175), H / 2); box(g, .05, w, .045, alu, 0, 0, H - .0225); box(g, .05, w, .07, alu, 0, 0, .035); return g;
}
function makeDoor() { const g = pane(1.08), b = stripeM; for (const z of [.52, .72]) box(g, .02, 1.0, .045, b, 0, 0, z, false); for (const s of [-1, 1]) box(g, .09, .025, .22, dark, 0, s * .44, .9); return g; }
function doorFrame(e) { const g = new T.Group(); for (const s of [-1, 1]) { const p = pane(1.15); p.position.set(e.x - .0, s * 1.075, 0); g.add(p); box(g, .11, .07, 1.2, mat('#3b4145', .5, .4), e.x, s * .515, .6); } box(g, .07, 3.3, .012, steel, e.x, 0, .006); return g; }
function makePuddle(e) {
  const g = new T.Group(), s = new T.Shape(), q = i => 1 + .07 * Math.sin(3 * i + e.look % 7) + .05 * Math.sin(5 * i + e.look % 11), N = 72;
  for (let i = 0; i <= N; i++) { const a = i / N * 2 * Math.PI, x = e.rx * q(a) * Math.cos(a), y = e.ry * q(a) * Math.sin(a); i ? s.lineTo(x, y) : s.moveTo(x, y); }
  const m = put(g, new T.ShapeGeometry(s), puddleM, e.x, e.y, .0065, false); m.renderOrder = 2;
  if (e.sign) { const w = new T.Group(), f = mat('#f5c400', .5);
    for (const q of [-1, 1]) { const p = new T.Group(); p.position.set(0, q * .085, .27); p.rotation.x = q * .3; w.add(p); box(p, .27, .012, .56, f, 0, 0, 0); const c = put(p, facing(.25, .5), signM, 0, q * .0075, 0, false); if (q < 0) c.rotation.z = Math.PI; } w.position.set(e.sign[0], e.sign[1], 0); g.add(w); }
  return g;
}

// ---------------------------------------------------------------- one run = everything that moves
const world = new T.Group(); scene.add(world); let rec, A, B, noiseTrails = [];
function makeRun(key) {
  const g = new T.Group(), run = rec.runs[key], nav = rec.task === 'navigate', col = RUNS[key][1], R = { g, run, key, objs: [], obst: [] };
  R.skin = new T.Group(); R.phys = new T.Group(); R.info = new T.Group(); g.add(R.skin, R.phys, R.info);
  R.robot = makeRobot(col); R.skin.add(R.robot);
  R.pb = solid(new T.BoxGeometry(.4, .4, .3), '#8fa3c8'); R.pp = solid(new T.BoxGeometry(.04, .18, .09), '#8fa3c8'); R.pf = [0, 1].map(() => solid(new T.BoxGeometry(.06, .012, .09), '#8fa3c8')); R.phys.add(R.pb, R.pp, ...R.pf);
  rec.objects.forEach(o => { const s = makeObject(o.asset_id), p = solid(physG(o.asset_id), o.slot || nav ? '#cdbb9a' : '#e79a6d'); R.skin.add(s); R.phys.add(p); R.objs.push({ o, s, p }); });
  const X = rec.extra || {}; if (X.kind === 'door_closing') R.skin.add(doorFrame(X)); if (X.kind === 'wet_floor') R.skin.add(makePuddle(X));
  rec.obstacles.forEach(o => { const s = X.kind === 'person_crossing' ? makePerson(X.look) : X.kind === 'door_closing' ? makeDoor() : makeTrolley(), p = solid(new T.BoxGeometry(2, 2, .8).translate(0, 0, .4), '#e58b7c'), a = arrow(ORANGE, .022); R.skin.add(s); R.phys.add(p); R.info.add(a); R.obst.push({ o, s, p, a, own: !!s.walk || X.kind === 'door_closing' }); });
  if (!nav) {
    const id = rec.objects[0].asset_id, sc = rec.objects[0].scale;
    R.film = new T.Mesh(physG(id).scale(1.035, 1.035, 1.02), new T.MeshStandardMaterial({ color: '#8fd0ff', roughness: .02, metalness: .1, transparent: true, opacity: 0, depthWrite: false })); R.objs[0].s.add(R.film);
    R.pull = arrow(ORANGE, .008); R.pullL = label(.03); R.grip = [arrow('#14171a', .0045), arrow('#14171a', .0045)];
    R.ghost = new T.Group(); const gg = physG(id).scale(sc, sc, sc); R.ghost.add(new T.Mesh(gg, new T.MeshBasicMaterial({ color: '#e0218a', transparent: true, opacity: .2, depthWrite: false, toneMapped: false })), new T.LineSegments(new T.EdgesGeometry(gg, 25), new T.LineBasicMaterial({ color: '#e0218a', toneMapped: false })));
    R.err = arrow('#e0218a', .0035); R.ghostL = label(.028); R.info.add(R.pull, R.pullL, ...R.grip, R.ghost, R.err, R.ghostL);
  }
  if (rec.event.includes('perception')) { const v = rec.glob.visibility_range; R.ring = new T.Mesh(new T.RingGeometry(v - .012, v, 96), new T.MeshBasicMaterial({ color: '#e0218a', transparent: true, opacity: .55, side: T.DoubleSide, toneMapped: false })); R.ring.position.z = .006; R.info.add(R.ring); }
  R.trail = trail(col, 0, nav ? .012 : .0035); R.trail.build(run.t.map((_, i) => nav ? new T.Vector3(run.r[i][0], run.r[i][1], .02) : new T.Vector3(...run.o[i][0]))); R.info.add(R.trail);
  world.add(g); return R;
}
const qa = new T.Quaternion(), qb = new T.Quaternion();
function sample(run, t) {
  const n = run.t.length - 1; let i = Math.min(n - 1, Math.max(0, Math.floor(t / .04))); while (i > 0 && run.t[i] > t) i--; while (i < n - 1 && run.t[i + 1] <= t) i++;
  const k = clamp((t - run.t[i]) / (run.t[i + 1] - run.t[i]), 0, 1), mix = (a, b) => a.map((v, j) => lerp(v, b[j], k));
  const o = run.o[i].map((a, j) => { const b = run.o[i + 1][j]; qa.set(a[4], a[5], a[6], a[3]); qb.set(b[4], b[5], b[6], b[3]); qa.slerp(qb, k); return [lerp(a[0], b[0], k), lerp(a[1], b[1], k), lerp(a[2], b[2], k), qa.w, qa.x, qa.y, qa.z]; });
  return { i, k, r: mix(run.r[i], run.r[i + 1]), o, b: run.b[i].map((a, j) => mix(a, run.b[i + 1][j])), f: mix(run.f[i], run.f[i + 1]), e: run.e[i], c: run.c[i], v: Math.hypot(run.r[i + 1][0] - run.r[i][0], run.r[i + 1][1] - run.r[i][1]) / (run.t[i + 1] - run.t[i]) };
}
const show = { forces: true, sensing: true, phys: false };
function place(R, objs, obst, r) {
  R.skin.visible = !show.phys; R.phys.visible = show.phys; R.robot.set(r);
  const hx = r[0] + .3 + r[3], hz = .56 + r[4]; R.hand = new T.Vector3(hx, r[1], hz);
  R.pb.position.set(r[0], r[1], .25); R.pb.rotation.z = r[2]; R.pp.position.set(hx - .075, r[1], hz); R.pf[0].position.set(hx, r[1] + .075 - r[5], hz); R.pf[1].position.set(hx, r[1] - .075 + r[6], hz);
  R.objs.forEach((x, i) => { const p = objs[i]; for (const m of [x.s, x.p]) { m.position.set(p[0], p[1], p[2]); m.quaternion.set(p[4], p[5], p[6], p[3]); m.scale.setScalar(p[7] ?? x.o.scale); } });
  R.obst.forEach((x, i) => { const p = obst[i], h = p[2] ?? x.o.half_size; x.s.position.set(p[0], p[1], 0); if (!x.own) x.s.scale.set(h / .3, h / .3, 1); x.p.position.set(p[0], p[1], 0); x.p.scale.set(h, h, 1); });
}
function updateRun(R, t) {
  const s = sample(R.run, t), G = rec.glob, nav = rec.task === 'navigate', on = G.event_onset, off = on + G.event_duration, live = {}; R.s = s; place(R, s.o, s.b, s.r); R.info.visible = true;
  R.robot.eyes(true); if (R.ring) { R.ring.visible = show.sensing; R.ring.position.x = s.r[0]; R.ring.position.y = s.r[1]; }
  R.trail.upTo(show.forces || show.sensing ? t / R.run.t[R.run.t.length - 1] : 0);
  if (!nav) {
    const o = s.o[0], slip = rec.event.includes('slip'), h = o[2] + .16; R.film.material.opacity = slip && t >= on ? .34 : 0;
    const pull = slip && t >= on && t < off && show.forces, F = G.disturbance_force * .022, a = Math.atan2(G.disturbance_dir_sin, G.disturbance_dir_cos);
    R.pull.visible = false; if (pull) R.pull.aim(o[0], o[1], o[2], F * Math.cos(a), 0, F * Math.sin(a));
    R.pullL.visible = slip && t >= on && show.forces; if (R.pullL.visible) { R.pullL.position.set(o[0], o[1], h + .03); R.pullL.say(pull ? `${G.disturbance_force.toFixed(1)} N pull, friction \u00d7${G.friction_multiplier.toFixed(2)}` : `friction \u00d7${G.friction_multiplier.toFixed(2)}`, '#c63c06'); }
    R.grip.forEach((g, i) => { g.visible = false; if (show.forces && s.f[i] > .3) { const y = i ? -1 : 1, l = .02 + s.f[i] * .006, py = s.r[1] + y * (.09 - s.r[5 + i]); g.aim(R.hand.x, py + y * l, R.hand.z, 0, -y * l, 0); } });
    const e = s.e && show.sensing; live.err = s.e ? Math.hypot(s.e[0] - o[0], s.e[1] - o[1]) : null; const gv = !!e && live.err > .004; R.ghost.visible = gv; R.err.visible = false; R.ghostL.visible = gv;
    if (gv) { R.ghost.position.set(s.e[0], s.e[1], o[2]); R.ghost.quaternion.copy(R.objs[0].s.quaternion); if (live.err > .014) R.err.aim(o[0], o[1], o[2] + .1, s.e[0] - o[0], s.e[1] - o[1], 0); R.ghostL.position.set(s.e[0], s.e[1], o[2] - .1); R.ghostL.say(`robot sees it ${(live.err * 1000).toFixed(0)} mm off`, '#b3126a'); }
    if (s.e) R.robot.eyes(!!s.e[2]); else R.robot.eyes(false);
    live.h = o[2] - .5; live.grip = (s.f[0] + s.f[1]) / 2;
  } else {
    R.obst.forEach((x, i) => { const t0 = on + x.o.delay, mv = t >= t0 && t < t0 + G.event_duration && show.forces; x.a.visible = false; if (mv) x.a.aim(s.b[i][0], s.b[i][1], .84, x.o.vx * .45, x.o.vy * .45, 0); });
    live.gap = gap(s.r, s.b); live.goal = Math.hypot(rec.env.goal_distance - s.r[0], s.r[1]);
  }
  R.live = live; return s;
}
const gap = (r, b) => Math.min(...b.map((p, i) => { const h = rec.obstacles[i].half_size + .2, x = Math.abs(p[0] - r[0]) - h, y = Math.abs(p[1] - r[1]) - h; return x > 0 && y > 0 ? Math.hypot(x, y) : Math.max(x, y, 0); }));

// ---------------------------------------------------------------- timeline: denoise -> settle -> physics
const abar = t => Math.cos((t / 1000 + .008) / 1.008 * Math.PI / 2) ** 2 / Math.cos(.008 / 1.008 * Math.PI / 2) ** 2;
let clock = 0, playing = true, speed = 1, total = 1, simLen = 1, mode = 'both', preset = 'over', g0 = [];
function frame(t) {
  const den = t < DENOISE, settle = !den && t < DENOISE + SETTLE; let cap;
  noiseTrails.forEach(x => x.upTo(den || settle ? Math.min(1, t / DENOISE) : 0));
  if (den || settle) {
    const n = rec.denoise.length - 1, u = den ? t / DENOISE * n : n, i = Math.min(n - 1, Math.floor(u)), k = u - i, a = rec.denoise[i], b = rec.denoise[i + 1];
    const mix = (p, q, e = k) => p.map((v, j) => lerp(v, q[j], e)), ob = a.o.map((p, j) => { const q = b.o[j], m = mix(p, q); qa.set(p[4], p[5], p[6], p[3]).slerp(qb.set(q[4], q[5], q[6], q[3]), k); return [m[0], m[1], m[2], qa.w, qa.x, qa.y, qa.z, m[7], m[8], m[9]]; }), bs = a.b.map((p, j) => mix(p, b.b[j]));
    if (settle) { const e = (t - DENOISE) / SETTLE, f = e * e * (3 - 2 * e), s0 = A.run; ob.forEach((p, j) => { const q = s0.o[0][j]; for (let c = 0; c < 3; c++) p[c] = lerp(p[c], q[c], f); qa.set(p[4], p[5], p[6], p[3]).slerp(qb.set(q[4], q[5], q[6], q[3]), f); [p[3], p[4], p[5], p[6]] = [qa.w, qa.x, qa.y, qa.z]; p[7] = lerp(p[7], rec.objects[j].scale, f); }); bs.forEach((p, j) => { p[0] = lerp(p[0], s0.b[0][j][0], f); p[1] = lerp(p[1], s0.b[0][j][1], f); p[2] = lerp(p[2], rec.obstacles[j].half_size, f); }); }
    place(A, ob, bs, A.run.r[0]); A.info.visible = false; A.robot.eyes(true); if (A.film) A.film.material.opacity = 0; A.s = null;
    g0 = mix(a.g, b.g).concat(ob[0] ? [ob[0][8], ob[0][9]] : [0, 0], bs[0] || []); const step = den ? Math.floor(u) : n, ts = lerp(rec.timesteps[i], rec.timesteps[i + 1], k);
    cap = den ? `Denoising the scene, step ${step} of ${n}: noise level ${Math.sqrt(1 - Math.min(1, abar(ts))).toFixed(2)}` : 'Repairing constraints and letting objects settle'; drawPanel(g0, null);
  } else {
    const s = t - DENOISE - SETTLE; updateRun(A, Math.min(s, A.run.t[A.run.t.length - 1])); updateRun(B, Math.min(s, B.run.t[B.run.t.length - 1])); const G = rec.glob, on = G.event_onset, off = on + G.event_duration, ev = rec.event !== 'perception_degradation';
    cap = `Physics ${s.toFixed(2)} s` + (ev && s >= on && s < off ? rec.task === 'navigate' ? ': trolleys crossing' : ': disturbance active' : ''); drawPanel(null, s);
  }
  $('cap').textContent = cap; $('seek').value = t / total * 1000; $('seek').setAttribute('aria-valuetext', cap); return !(den || settle);
}

// ---------------------------------------------------------------- cameras and drawing
const VIEW = { over: r => r.task === 'navigate' ? [[r.env.goal_distance * .5 - .4, -5.4, 3.5], [r.env.goal_distance * .5, 0, .25]] : [[2.2, -1.75, 1.62], [.42, .02, .68]],
  close: r => r.task === 'navigate' ? [[-2.1, -1.5, 1.7], [.6, 0, .4]] : [[1.27, -.6, .87], [.66, 0, .62]], top: r => r.task === 'navigate' ? [[r.env.goal_distance * .5 - .01, 0, 8], [r.env.goal_distance * .5, 0, 0]] : [[.62, 0, 3], [.63, 0, .5]] };
let tween = null;
function setView(p, jump) { preset = p; for (const b of document.querySelectorAll('[name=cam]')) b.checked = b.value === p; orbit.enabled = p !== 'eye'; if (p === 'eye') return; const [a, b] = VIEW[p](rec), v = 1, to = { p: new T.Vector3(...b).lerp(new T.Vector3(...a), v), q: new T.Vector3(...b) };
  if (jump) { cam.position.copy(to.p); orbit.target.copy(to.q); orbit.update(); } else tween = { p0: cam.position.clone(), q0: orbit.target.clone(), ...to, k: 0 }; }
const portrait = () => { const r = $('stage').getBoundingClientRect(); return r.width / r.height < 1.15; };
const eyeCam = new T.PerspectiveCamera(62, 1, .02, 60), shifted = new T.PerspectiveCamera(36, 1, .02, 60);
function draw(split) {
  const w = $('stage').clientWidth, h = $('stage').clientHeight, both = split && mode === 'both', col = portrait(), list = !split ? [A] : both ? [A, B] : [mode === 'ppo' ? B : A];
  gl.setScissorTest(true);
  list.forEach((R, i) => {
    const vw = both && !col ? w / 2 : w, vh = both && col ? h / 2 : h, x = both && !col ? i * w / 2 : 0, y = both && col ? (1 - i) * h / 2 : 0; let c = cam;
    if (preset === 'eye') { c = eyeCam; const r = R.s ? R.s.r : R.run.r[0]; c.position.set(r[0] + .03, r[1], 1.33); c.lookAt(r[0] + (rec.task === 'navigate' ? 2.2 : .72), r[1], rec.task === 'navigate' ? .3 : .52); }
    else if (preset === 'close' && R.hand) { c = shifted; c.copy(cam); const nav = rec.task === 'navigate', d = nav ? new T.Vector3(R.pb.position.x, R.pb.position.y, 0) : R.hand.clone().sub(new T.Vector3(.66, 0, .56)); if (!nav) d.x *= .5; c.position.add(d); }
    c.aspect = vw / vh; if (c !== eyeCam) c.fov = 2 * Math.atan(Math.tan(Math.PI / 10) * clamp(1.12 / c.aspect, 1, 1.75)) * 180 / Math.PI; c.updateProjectionMatrix(); c.updateMatrixWorld();
    A.g.visible = R === A; B.g.visible = R === B; tableSkin.visible = !show.phys; tablePhys.visible = show.phys;
    for (const g of walls) g.visible = (c.position.x - g.position.x) * g.normal.x + (c.position.y - g.position.y) * g.normal.y > .05 && !(preset === 'top');
    gl.setViewport(x, y, vw, vh); gl.setScissor(x, y, vw, vh); gl.render(scene, c);
  });
  $('stage').dataset.split = both ? col ? 'rows' : 'cols' : 'one';
  for (const [R, id] of [[A, 'hA'], [B, 'hB']]) { const el = $(id), vis = split && list.includes(R); el.hidden = !vis; if (!vis) continue; const L = R.live, over = clock - DENOISE - SETTLE >= R.run.end - .001, st = el.querySelector('b');
    const txt = over ? WHY[R.run.reason] || R.run.reason : rec.task === 'navigate' ? 'Driving to the goal' : R.s.f[0] > .3 && L.h > .1 ? 'Holding' : R.s.f[0] > .3 ? 'Gripping' : R.s.r[3] > .01 ? 'Reaching' : 'Looking for the object';
    if (st.textContent !== txt) st.textContent = txt; st.className = over ? R.run.success ? 'ok' : 'bad' : '';
    el.querySelector('small').textContent = rec.task === 'navigate' ? `${R.s.v.toFixed(1)} m/s, ${L.gap.toFixed(2)} m to nearest trolley, ${L.goal.toFixed(1)} m to goal` : `grip ${L.grip.toFixed(1)} N, object centre ${(L.h * 1000).toFixed(0)} mm above bench`; }
}
function resize() { const s = $('stage'); gl.setSize(s.clientWidth, s.clientHeight, false); dirty = true; chart(); }

// ---------------------------------------------------------------- side panel
const GI = ['event_onset', 'event_duration', 'disturbance_force', 0, 0, 'friction_multiplier', 'sensor_noise_std', 'occlusion_dropout_prob', 'visibility_range', 'calib_yaw_err', 'calib_tx', 'calib_ty'];
const P = { slip: [['Friction multiplier', 5, .05, 1, v => '\u00d7' + v.toFixed(2)], ['Pull force', 2, 0, 12, v => v.toFixed(1) + ' N'], ['Slip starts at', 0, .3, 4, v => v.toFixed(2) + ' s'], ['Pull lasts', 1, .1, 1.5, v => v.toFixed(2) + ' s']],
  perc: [['Sensor noise', 6, 0, .04, v => (v * 1000).toFixed(0) + ' mm'], ['Dropped frames', 7, 0, .7, v => (v * 100).toFixed(0) + ' %'], ['Sees up to', 8, .8, 3, v => v.toFixed(2) + ' m'], ['Camera twist', 9, -5, 5, v => v.toFixed(1) + '\u00b0'], ['Camera offset', 10, -.05, .05, v => (v * 1000).toFixed(0) + ' mm']],
  obj: [['Object mass', 12, .05, 1.2, v => v.toFixed(2) + ' kg'], ['Object friction', 13, .05, 1, v => v.toFixed(2)]],
  obst: [['Crossing starts at', 0, .3, 4, v => v.toFixed(2) + ' s'], ['Crossing lasts', 1, .1, 1.5, v => v.toFixed(2) + ' s'], ['Trolley speed', -1, 0, 1.9, v => v.toFixed(2) + ' m/s'], ['Trolley width', 16, .12, .4, v => (v * 2).toFixed(2) + ' m'], ['Starts beside path', 15, -2.2, 2.2, v => v.toFixed(2) + ' m']] };
let rows = [];
function buildPanel() {
  const e = rec.event; rows = e === 'moving_obstacle' ? P.obst : [...(e.includes('slip') ? P.slip : []), ...(e.includes('perc') ? P.perc : []), ...P.obj];
  $('params').replaceChildren(...rows.map(r => { const li = document.createElement('li'); li.innerHTML = '<span></span><output></output><i><b></b></i>'; li.firstChild.textContent = r[0]; return li; }));
  $('lead').textContent = `${EV[e][1]}. Requested severity ${rec.requested.toFixed(2)}, generated ${rec.severity.toFixed(3)}.`;
  $('pick').textContent = rec.selected ? `Picked on purpose to show the learned policy winning (sample ${rec.sample + 1} of ${rec.drawn}). Not typical.` : `First valid sample the model drew (${rec.valid} of ${rec.drawn} were valid). Not hand-picked.`; $('pick').className = rec.selected ? 'sel' : '';
  $('ct').textContent = rec.task === 'navigate' ? 'Gap to nearest trolley (m)' : 'Object height above the bench (mm)';
}
function drawPanel(noisy, s) {
  const G = rec.glob, o = rec.objects[0], b = rec.obstacles[0], fin = noisy || [...GI.map(k => k ? G[k] : 0), o?.mass || 0, o?.friction || 0, ...(b ? [b.x0, b.y0, b.half_size, b.vx, b.vy] : [])]; // 14.. = obstacle x y half vx vy
  const get = i => i === -1 ? Math.hypot(fin[17], fin[18]) : fin[i], li = $('params').children;
  rows.forEach((r, i) => { const v = get(r[1]) ?? 0, el = li[i]; el.children[1].textContent = r[4](v); el.children[2].firstChild.style.width = clamp((v - r[2]) / (r[3] - r[2]), 0, 1) * 100 + '%'; });
  $('params').classList.toggle('noisy', !!noisy); $('play-x').setAttribute('x1', cx(s ?? 0)); $('play-x').setAttribute('x2', cx(s ?? 0)); $('play-x').style.opacity = s === null ? 0 : 1;
}
let CW = 300; const CH = 120, cx = s => 34 + clamp(s / simLen, 0, 1) * (CW - 40);
function chart() {
  if (!rec) return; const svg = $('chart'); CW = svg.clientWidth || 300; svg.setAttribute('viewBox', `0 0 ${CW} ${CH}`); const nav = rec.task === 'navigate';
  const val = R => R.t.map((_, i) => nav ? gap(R.r[i], R.b[i]) : Math.max(-60, (R.o[i][0][2] - .5) * 1000)), a = val(rec.runs.baseline), b = val(rec.runs.ppo), hi = nav ? 2 : 300, lo = nav ? 0 : -60, y = v => CH - 18 - clamp((v - lo) / (hi - lo), 0, 1) * (CH - 30), G = rec.glob;
  const line = (R, v, c) => `<path d="${v.map((q, i) => (i ? 'L' : 'M') + cx(R.t[i]).toFixed(1) + ' ' + y(q).toFixed(1)).join('')}" stroke="${c}"/>`, ticks = nav ? [0, 1, 2] : [0, 100, 200, 300];
  $('plot').innerHTML = (rec.event !== 'perception_degradation' ? `<rect x="${cx(G.event_onset)}" y="8" width="${Math.max(2, cx(G.event_onset + G.event_duration) - cx(G.event_onset))}" height="${CH - 26}"/>` : '') + ticks.map(t => `<line x1="34" x2="${CW - 6}" y1="${y(t)}" y2="${y(t)}"/><text x="28" y="${y(t) + 4}" text-anchor="end">${t}</text>`).join('') + line(rec.runs.baseline, a, 'var(--scr)').replace('/>', ' style="stroke-width:5"/>') + line(rec.runs.ppo, b, 'var(--ppo)') + `<text x="34" y="${CH - 3}">0 s</text><text x="${CW - 6}" y="${CH - 3}" text-anchor="end">${simLen.toFixed(1)} s</text>`;
}

// ---------------------------------------------------------------- loading a scene, controls, loop
let all = [], dirty = true;
const slug = r => r.id.replace(/_/g, '-');
function load(r, keep) {
  rec = r; for (const R of [A, B]) if (R) { R.g.traverse(o => o.geometry && o.geometry.dispose()); world.remove(R.g); } noiseTrails.forEach(t => { t.geometry.dispose(); world.remove(t); });
  buildRoom(r); A = makeRun('baseline'); B = makeRun('ppo'); simLen = Math.max(...Object.values(r.runs).map(x => x.t[x.t.length - 1])); total = DENOISE + SETTLE + simLen + .4;
  noiseTrails = [...r.objects.map((_, i) => ['o', i, 2]), ...r.obstacles.map((_, i) => ['b', i, 0])].map(([k, i, z]) => { const t = trail(ORANGE, 0, k === 'b' ? .009 : .0025); t.material.opacity = .5; t.build(r.denoise.map(d => new T.Vector3(d[k][i][0], d[k][i][1], z ? d[k][i][2] : .42))); world.add(t); return t; });
  const pct = v => v / total * 100 + '%', G = r.glob, s0 = DENOISE + SETTLE; $('segD').style.width = pct(DENOISE + SETTLE); const hasE = r.event !== 'perception_degradation'; $('segE').hidden = !hasE; $('segE').style.left = pct(s0 + G.event_onset); $('segE').style.width = pct(G.event_duration);
  for (const b of document.querySelectorAll('[name=ev]')) b.checked = b.value === r.event; for (const b of document.querySelectorAll('[name=sev]')) b.checked = !r.selected && +b.value === r.requested; $('win').setAttribute('aria-pressed', r.selected);
  buildPanel(); chart(); if (!keep) clock = 0; setView(preset === 'eye' ? 'eye' : 'over', true); dirty = true; if (location.hash.slice(1) !== slug(r)) history.replaceState(null, '', '#' + slug(r));
}
const pickScene = () => { const e = document.querySelector('[name=ev]:checked').value, s = +(document.querySelector('[name=sev]:checked')?.value || .6); load(all.find(r => r.event === e && r.requested === s && !r.selected)); setPlay(true); };
const setPlay = p => { playing = p; $('play').textContent = p ? 'Pause' : 'Play'; };
const toggle = () => { if (!playing && clock >= total - .01) clock = 0; setPlay(!playing); };
function bind() {
  $('evs').innerHTML = Object.entries(EV).map(([k, v]) => `<label><input type="radio" name="ev" id="ev-${k}" value="${k}"><span>${v[0]}</span></label>`).join('');
  for (const e of document.querySelectorAll('[name=ev],[name=sev]')) e.onchange = pickScene;
  for (const e of document.querySelectorAll('[name=cam]')) e.onchange = () => { setView(e.value); dirty = true; };
  for (const e of document.querySelectorAll('[name=who]')) e.onchange = () => { mode = e.value; dirty = true; };
  for (const k of ['forces', 'sensing', 'phys']) $(k).onchange = e => { show[k] = e.target.checked; dirty = true; };
  $('win').onclick = () => { load(all.find(r => r.selected)); setPlay(true); }; $('play').onclick = toggle; $('speed').onchange = e => speed = +e.target.value;
  $('seek').oninput = e => { clock = e.target.value / 1000 * total; setPlay(false); dirty = true; };
  $('gen').onclick = () => { clock = 0; setPlay(true); }; $('sim').onclick = () => { clock = DENOISE + SETTLE; setPlay(true); };
  addEventListener('keydown', e => { if (/^(INPUT|SELECT|BUTTON|SUMMARY)$/.test(e.target.tagName) && e.code !== 'Escape') return; if (e.code === 'Space') { e.preventDefault(); toggle(); } if (e.code === 'ArrowRight' || e.code === 'ArrowLeft') { clock = clamp(clock + (e.code === 'ArrowRight' ? .1 : -.1), 0, total); setPlay(false); dirty = true; } });
  addEventListener('hashchange', () => { const r = all.find(x => slug(x) === location.hash.slice(1)); if (r && r !== rec) load(r); });
  orbit.addEventListener('change', () => dirty = true); new ResizeObserver(resize).observe($('stage'));
}
let prev = 0;
function tick(now) {
  if (clip.on) return; requestAnimationFrame(tick); const dt = Math.min(.1, (now - prev) / 1000); prev = now;
  if (tween) { tween.k = Math.min(1, tween.k + dt * 1.8); const e = 1 - (1 - tween.k) ** 3; cam.position.lerpVectors(tween.p0, tween.p, e); orbit.target.lerpVectors(tween.q0, tween.q, e); if (tween.k === 1) tween = null; dirty = true; }
  if (preset !== 'eye') orbit.update(); if (playing) { clock += dt * speed; if (clock >= total) { clock = total; setPlay(false); } dirty = true; }
  if (dirty && !window.labManual) { dirty = false; draw(frame(clock)); }
}
// Dataset rendering (scripts/render_worldmodel_data.js): one run, recorded frames only, no overlays, no interpolation, fixed camera per clip.
const clip = {
  on: false,
  open(r, o) { // o: { w, h, fov, cam: [x, y, z], at: [x, y, z], sun: [azimuth rad, height m, warmth 0..1, strength] }
    if (rec) for (const R of [A, B]) if (R) { R.g.traverse(e => e.geometry && e.geometry.dispose()); world.remove(R.g); } noiseTrails.forEach(t => { t.geometry.dispose(); world.remove(t); }); noiseTrails = [];
    clip.on = window.labManual = true; clip.box = null; rec = r; buildRoom(r); A = B = makeRun('ppo'); A.info.visible = A.phys.visible = tablePhys.visible = false; A.skin.visible = tableSkin.visible = true;
    gl.setPixelRatio(1); gl.setSize(o.w, o.h, false); gl.setScissorTest(false); gl.setViewport(0, 0, o.w, o.h);
    const [az, ht, warm, k] = o.sun, q = sun.target.position; sun.position.set(q.x + 3.3 * Math.cos(az), q.y + 3.3 * Math.sin(az), ht); sun.color.set('#ffffff').lerp(new T.Color('#ffd9a8'), warm); sun.intensity = 3.6 * k;
    cam.fov = o.fov; cam.aspect = o.w / o.h; cam.position.set(...o.cam); cam.up.set(0, 0, 1); cam.lookAt(...o.at); cam.updateProjectionMatrix(); cam.updateMatrixWorld(); clip.o = o;
    clip.gait = null; if (A.obst[0]?.s.walk) { // walking pose from the recorded path: distance sets the phase, speed the amplitude, direction the heading
      const b = A.run.b.map(f => f[0]), d = r.extra.dir; let ph = 0, amt = 0, yaw = Math.atan2(d[1], d[0]); clip.gait = b.map((p, i) => { const q = b[Math.max(0, i - 1)], dx = p[0] - q[0], dy = p[1] - q[1], s = Math.hypot(dx, dy); ph += s / 1.3 * 2 * Math.PI; amt += .5 * (Math.min(1, s / .072) - amt);
        if (s > .012) { let e = Math.atan2(dy, dx) - yaw; e = Math.atan2(Math.sin(e), Math.cos(e)); yaw += clamp(e, -.7, .7); } return [ph, amt, yaw]; }); }
    for (const g of walls) g.visible = (cam.position.x - g.position.x) * g.normal.x + (cam.position.y - g.position.y) * g.normal.y > .05;
  },
  region() { // screen rectangle that can change: moving bodies plus everything their shadows sweep on the way down to the floor
    const bb = new T.Box3(), v = new T.Vector3(), L = sun.target.position.clone().sub(sun.position).normalize(), { w, h } = clip.o; let x0 = 1, y0 = 1, x1 = -1, y1 = -1;
    for (const m of [A.robot, ...A.objs.map(q => q.s), ...A.obst.map(q => q.s)]) { bb.setFromObject(m).expandByScalar(.03);
      for (let i = 0; i < 16; i++) { v.set(i & 1 ? bb.max.x : bb.min.x, i & 2 ? bb.max.y : bb.min.y, i & 4 ? bb.max.z : bb.min.z); if (i & 8) v.addScaledVector(L, Math.max(0, v.z) / -L.z);
        v.applyMatrix4(cam.matrixWorldInverse); if (v.z > -.05) return [0, 0, w, h]; v.applyMatrix4(cam.projectionMatrix); x0 = Math.min(x0, v.x); x1 = Math.max(x1, v.x); y0 = Math.min(y0, v.y); y1 = Math.max(y1, v.y); } }
    const X = q => Math.min(w, Math.max(0, (q + 1) / 2 * w)), Y = q => Math.min(h, Math.max(0, (q + 1) / 2 * h)); return [Math.floor(X(x0)) - 12, Math.floor(Y(y0)) - 12, Math.ceil(X(x1)) + 12, Math.ceil(Y(y1)) + 12];
  },
  frame(i, full) { const R = A.run; place(A, R.o[i], R.b[i], R.r[i]); if (clip.gait) A.obst[0].s.walk(...clip.gait[i]); A.robot.eyes(!!R.eye[i]); world.updateMatrixWorld(true); const b = clip.region(), p = clip.box; clip.box = b;
    if (p && !full) { const x = Math.min(b[0], p[0]), y = Math.min(b[1], p[1]); gl.setScissorTest(true); gl.setScissor(x, y, Math.max(b[2], p[2]) - x, Math.max(b[3], p[3]) - y); } else gl.setScissorTest(false); gl.render(scene, cam); },
  matrices: () => ({ view: cam.matrixWorldInverse.elements.slice(), proj: cam.projectionMatrix.elements.slice() }),
  read(buf) { const g = gl.getContext(), w = gl.domElement.width, h = gl.domElement.height; buf = buf && buf.length === w * h * 4 ? buf : new Uint8Array(w * h * 4); g.readPixels(0, 0, w, h, g.RGBA, g.UNSIGNED_BYTE, buf); return buf; } // bottom row first
};
async function start() {
  const r = await fetch('replays.json'); if (!r.ok) throw new Error(r.status); const rd = r.body.getReader(), parts = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); n += value.length; $('msg').textContent = `Loading recorded physics, ${(n / 1e6).toFixed(1)} MB`; }
  all = JSON.parse(await new Blob(parts).text()); bind(); gl.setSize($('stage').clientWidth, $('stage').clientHeight, false);
  load(all.find(x => slug(x) === location.hash.slice(1)) || all.find(x => x.id === 'slip_and_perception-030') || all[0]); $('msg').remove();
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) { clock = DENOISE + SETTLE + 2.2; setPlay(false); } requestAnimationFrame(t => { prev = t; tick(t); });
  window.lab = { all, clip, load: id => load(all.find(x => x.id === id)), at: t => { clock = t; draw(frame(t)); }, view: setView, set: o => { Object.assign(show, o); if (o.mode) { mode = o.mode; for (const b of document.querySelectorAll('[name=who]')) b.checked = b.value === mode; } for (const k of ['forces', 'sensing', 'phys']) $(k).checked = show[k]; }, pose: (p, q) => { cam.position.set(...p); orbit.target.set(...q); orbit.update(); }, get total() { return total; }, get current() { return rec; }, SIM: DENOISE + SETTLE };
}
start().catch(e => { $('msg').textContent = location.protocol === 'file:' ? 'Open this page through a web server: run "python3 -m http.server" in this folder, then visit localhost:8000.' : 'The recorded physics did not load: ' + e.message; });
}
