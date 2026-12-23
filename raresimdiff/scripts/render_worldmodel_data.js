// Renders the world-model rollouts with the 3D lab (docs/lab3d) to one MP4 per clip, packed as one .tar per shard.
//   FFMPEG=$(python -c "import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())") node scripts/render_worldmodel_data.js data/worldmodel_v1 [--workers 4] [--only shard_000]
// Every frame is one recorded MuJoCo state: no interpolation, no overlays. Resumable: finished shards are skipped, a shard appears only
// when it is complete. Needs Playwright with Chromium; software WebGL is enough (about 27 frames/s on 4 cores). Set GL=gl-egl to try a GPU.
const { chromium } = require('playwright'), http = require('http'), fs = require('fs'), path = require('path'), zlib = require('zlib'), { spawn } = require('child_process');
const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i < 0 ? d : process.argv[i + 1]; };
const DATA = path.resolve(process.argv[2]), LAB = path.resolve(__dirname, '../docs/lab3d'), W = +arg('width', 384), H = +arg('height', 224), SS = +arg('ss', 1), CRF = arg('crf', '18'), N = +arg('workers', 4), FPS = 12.5;
const TYPE = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json' }, sinks = new Map(), IN = path.join(DATA, 'rollouts'), OUT = path.join(DATA, 'video');
const srv = http.createServer((q, r) => {
  if (q.method === 'POST') { // one raw RGBA frame for the encoder of this page
    const s = sinks.get(q.url); if (!s) { r.writeHead(410); return r.end(); } const parts = []; q.on('data', d => parts.push(d)); q.on('end', () => { s.write(Buffer.concat(parts)); r.end(); }); return; }
  const u = q.url === '/' ? 'index.html' : path.normalize(q.url.split('?')[0]); if (u.endsWith('replays.json')) { r.writeHead(200, { 'content-type': TYPE['.json'] }); return fs.createReadStream(path.join(LAB, 'replays.json')).pipe(r); }
  fs.readFile(path.join(LAB, u), (e, d) => { r.writeHead(e ? 404 : 200, { 'content-type': TYPE[path.extname(u)] || 'text/plain' }); r.end(d); });
});
function encoder(file) {
  const p = spawn(process.env.FFMPEG || 'ffmpeg', ['-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', `${W * SS}x${H * SS}`, '-framerate', String(FPS), '-i', '-', '-vf', `vflip,scale=${W}:${H}:flags=area`,
    '-c:v', 'libx264', '-threads', '1', '-crf', CRF, '-preset', 'medium', '-pix_fmt', 'yuv444p', '-movflags', '+faststart', file], { stdio: ['pipe', 'inherit', 'inherit'] });
  return { write: b => p.stdin.write(b), end: () => new Promise((ok, no) => { p.on('close', c => c ? no(new Error('ffmpeg exit ' + c)) : ok()); p.stdin.end(); }) };
}
function tar(file, entries) { // minimal deterministic ustar writer
  const fd = fs.openSync(file, 'w'), oct = (v, n) => v.toString(8).padStart(n - 1, '0') + '\0';
  for (const [name, data] of entries) { const h = Buffer.alloc(512); h.write(name, 0); h.write(oct(0o644, 8), 100); h.write(oct(0, 8), 108); h.write(oct(0, 8), 116); h.write(oct(data.length, 12), 124); h.write(oct(0, 12), 136); h.write('        ', 148); h.write('0', 156); h.write('ustar\0' + '00', 257);
    h.write(h.reduce((a, b) => a + b, 0).toString(8).padStart(6, '0') + '\0 ', 148); fs.writeSync(fd, h); fs.writeSync(fd, data); fs.writeSync(fd, Buffer.alloc((512 - data.length % 512) % 512)); }
  fs.writeSync(fd, Buffer.alloc(1024)); fs.closeSync(fd);
}
(async () => {
  fs.mkdirSync(OUT, { recursive: true }); await new Promise(k => srv.listen(0, k)); const url = `http://localhost:${srv.address().port}/`;
  const queue = fs.readdirSync(IN).filter(f => f.endsWith('.jsonl.gz')).sort().map(f => f.replace('.jsonl.gz', '')).filter(s => (!arg('only') || arg('only').split(',').includes(s)) && !fs.existsSync(path.join(OUT, s + '.tar')));
  console.log(`${queue.length} shards to render at ${W}x${H} (${SS}x supersampled), ${N} workers`); const t0 = Date.now(); let frames = 0, bytes = 0, failed = false; const stopAt = +arg('minutes', 0) * 60000;
  await Promise.all([...Array(N).keys()].map(async w => {
    const gl = process.env.GL || 'swiftshader', b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=' + gl, '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] });
    try {
      const p = await b.newPage({ viewport: { width: 640, height: 400 } }); p.on('pageerror', e => { console.error('page error', e.message); failed = true; });
      await p.addInitScript(ss => { window.labManual = true; window.labNoAA = ss > 1; }, SS); await p.goto(url); await p.waitForFunction(() => window.lab);
      while (queue.length && !failed && !(stopAt && Date.now() - t0 > stopAt)) {
        const shard = queue.shift(), clips = zlib.gunzipSync(fs.readFileSync(path.join(IN, shard + '.jsonl.gz'))).toString().trim().split('\n').map(JSON.parse), tmp = path.join(OUT, '.' + shard); fs.mkdirSync(tmp, { recursive: true }); const entries = [], ts = Date.now(); let nf = 0;
        for (const c of clips) {
          const f = path.join(tmp, c.id + '.mp4'), key = '/frame/' + w, s = encoder(f); sinks.set(key, s);
          const m = await p.evaluate(async ([c, o, key]) => {
            const t = Array.from({ length: c.run.r.length }, (_, i) => i * .08), run = { ...c.run, t }; lab.clip.open({ ...c, runs: { ppo: run } }, o); let buf;
            for (let i = 0; i < t.length; i++) { lab.clip.frame(i); buf = lab.clip.read(buf); const r = await fetch(key, { method: 'POST', body: buf }); if (!r.ok) throw new Error('sink ' + r.status); } return lab.clip.matrices(); }, [c, { ...c.camera, w: W * SS, h: H * SS }, key]);
          sinks.delete(key); await s.end(); const d = fs.readFileSync(f); entries.push([c.id + '.mp4', d], [c.id + '.json', Buffer.from(JSON.stringify(m))]); nf += c.run.r.length; bytes += d.length;
        }
        tar(path.join(tmp, 'out.tar'), entries); fs.renameSync(path.join(tmp, 'out.tar'), path.join(OUT, shard + '.tar')); fs.rmSync(tmp, { recursive: true }); frames += nf; const el = (Date.now() - t0) / 1000;
        console.log(`${shard}: ${clips.length} clips, ${nf} frames, ${((Date.now() - ts) / nf).toFixed(0)} ms/frame here, ${(frames / el).toFixed(1)} frames/s overall, ${(bytes / 1e6).toFixed(1)} MB, ${queue.length} left`);
      }
    } catch (e) { console.error(e); failed = true; } finally { await b.close(); }
  }));
  srv.close(); if (failed) process.exitCode = 1;
})();
