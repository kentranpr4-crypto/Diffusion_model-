// Records the 3D lab viewer (docs/lab3d) to MP4, frame by frame, so the result does not depend on machine speed.
//   FFMPEG=$(python -c "import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())") \
//   node scripts/record_lab3d.js out.mp4 object_slip-085 moving_obstacle-085 ...
// Needs Playwright with Chromium. Software WebGL works (about 0.4 s per frame); a GPU is only faster.
const { chromium } = require('playwright'), http = require('http'), fs = require('fs'), os = require('os'), path = require('path'), { execFileSync } = require('child_process');
const ROOT = path.resolve(__dirname, '../docs/lab3d'), [out, ...ids] = process.argv.slice(2), FPS = +(process.env.FPS || 20), W = 1280, H = 720;
const TYPE = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json' };
const srv = http.createServer((q, r) => { const f = path.join(ROOT, q.url === '/' ? 'index.html' : path.normalize(q.url.split('?')[0])); fs.readFile(f, (e, d) => { r.writeHead(e ? 404 : 200, { 'content-type': TYPE[path.extname(f)] || 'text/plain' }); r.end(d); }); });
const css = 'header,aside,footer{display:none!important}body{display:block!important}#stage{height:100vh!important}#cap{bottom:54px!important}#tag{position:absolute;inset:auto 0 0;height:42px;display:flex;align-items:center;justify-content:center;background:#14171a;color:#fff;font:500 16px Barlow,"Segoe UI",Arial,sans-serif;z-index:3}';
(async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lab3d-')); await new Promise(k => srv.listen(0, k));
  const b = await chromium.launch({ args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }), p = await b.newPage({ viewport: { width: W, height: H }, colorScheme: 'light' });
  p.on('pageerror', e => { console.error(e); process.exitCode = 1; });
  await p.goto(`http://localhost:${srv.address().port}/`); await p.waitForFunction(() => window.lab); await p.evaluate(() => { window.labManual = true; }); await p.addStyleTag({ content: css }); let n = 0;
  for (const id of ids) {
    const total = await p.evaluate(id => { lab.load(id); const r = lab.all.find(x => x.id === id), t = document.getElementById('tag') || document.getElementById('stage').appendChild(Object.assign(document.createElement('div'), { id: 'tag' }));
      const name = document.getElementById('ev-' + r.event).nextElementSibling.textContent;
      t.textContent = `${name}, severity ${r.requested.toFixed(2)}. ${r.selected ? 'Selected to illustrate, not typical' : 'First valid sample, not hand-picked'}. MuJoCo simulation, visual skin.`; return lab.total; }, id);
    await p.waitForTimeout(150);
    for (let t = 0; t < total; t += 1 / FPS) {
      await p.evaluate(t => { const nav = lab.current.task === 'navigate', g = lab.current.env.goal_distance, k = Math.min(1, Math.max(0, (t - lab.SIM) / 2)), e = k * k * (3 - 2 * k), w = Math.sin(t * .35) * .12, mix = (a, b) => a.map((v, i) => v + (b[i] - v) * e);
        nav ? lab.pose(mix([g / 2 - .4 + w, -5, 3.1], [g / 2 - 1.5 + w, -4.3, 2.5]), [g / 2, 0, .3]) : lab.pose(mix([2.2 + w, -1.75, 1.62], [1.62 + w, -1.18, 1.2]), mix([.42, .02, .68], [.56, .02, .66])); lab.at(t); }, t);
      await p.screenshot({ type: 'jpeg', quality: 94, path: path.join(tmp, String(n++).padStart(5, '0') + '.jpg') });
    }
    console.log(id, n, 'frames');
  }
  await b.close(); srv.close();
  execFileSync(process.env.FFMPEG || 'ffmpeg', ['-y', '-loglevel', 'error', '-framerate', String(FPS), '-i', path.join(tmp, '%05d.jpg'), '-c:v', 'libx264', '-crf', '23', '-preset', 'slow', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out]);
  fs.rmSync(tmp, { recursive: true }); console.log('wrote', out);
})();
