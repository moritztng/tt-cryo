"""Single-file embedded HTML/CSS/SVG/Canvas live QC dashboard (zero npm/CDN dependencies)."""

from __future__ import annotations

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>tt-microscopy live | QuietBox 2 Cryo-EM QC</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #121826;
    --panel-2: #182132;
    --border: #253147;
    --text: #e6edf7;
    --muted: #8fa1be;
    --accent: #38bdf8;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.4;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 14px 22px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .brand h1 {
    margin: 0;
    font-size: 18px;
    font-weight: 700;
    letter-spacing: 0.2px;
  }
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: rgba(52, 211, 153, 0.14);
    color: var(--green);
    border: 1px solid rgba(52, 211, 153, 0.35);
  }
  .badge.paused {
    background: rgba(251, 191, 36, 0.15);
    color: var(--amber);
    border-color: rgba(251, 191, 36, 0.4);
  }
  .badge.round {
    background: rgba(56, 189, 248, 0.14);
    color: var(--accent);
    border-color: rgba(56, 189, 248, 0.35);
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  button {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 7px 12px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.12s, border-color 0.12s;
  }
  button:hover { background: #223049; border-color: var(--accent); }
  button.primary { background: #0284c7; border-color: #38bdf8; color: #fff; }
  button.primary:hover { background: #0369a1; }
  button.active { background: rgba(167, 139, 250, 0.22); border-color: var(--purple); color: #ede9fe; }
  main {
    max-width: 1480px;
    margin: 0 auto;
    padding: 18px 22px 32px;
    display: grid;
    gap: 16px;
  }
  .kpis {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 12px;
  }
  .kpi {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }
  .kpi .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); }
  .kpi .val { font-size: 24px; font-weight: 700; margin-top: 4px; }
  .kpi .sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .grid-2 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
    gap: 16px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }
  .card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
  }
  .card h2 {
    margin: 0;
    font-size: 14px;
    font-weight: 600;
    color: var(--text);
  }
  .muted { color: var(--muted); font-size: 12px; }
  canvas {
    width: 100%;
    height: 185px;
    background: #0d1320;
    border-radius: 7px;
    border: 1px solid #1d283d;
    display: block;
  }
  .chips-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 10px;
  }
  .chip-card {
    background: var(--panel-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }
  .chip-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-weight: 600;
    font-size: 13px;
  }
  .chip-meta { font-size: 12px; color: var(--muted); margin-top: 4px; }
  .bar-bg { height: 6px; background: #0d1320; border-radius: 999px; margin-top: 8px; overflow: hidden; }
  .bar-fill { height: 100%; background: var(--accent); transition: width 0.25s; }
  .gallery {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(108px, 1fr));
    gap: 10px;
  }
  .cls-tile {
    background: #0d1320;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px;
    text-align: center;
  }
  .cls-tile.selected { border-color: var(--green); box-shadow: 0 0 0 1px rgba(52, 211, 153, 0.25); }
  .cls-tile img {
    width: 88px;
    height: 88px;
    image-rendering: pixelated;
    border-radius: 5px;
    background: #000;
    display: block;
    margin: 0 auto 5px;
  }
  .cls-score { font-size: 12px; font-weight: 700; }
  .cls-sub { font-size: 10px; color: var(--muted); }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
  }
  th, td {
    text-align: left;
    padding: 6px 8px;
    border-bottom: 1px solid #1d283d;
  }
  th { color: var(--muted); font-weight: 600; }
  .pill-ok { color: var(--green); font-weight: 600; }
  .pill-fail { color: var(--red); font-weight: 600; }
  .events {
    max-height: 200px;
    overflow-y: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11px;
    background: #0d1320;
    border: 1px solid #1d283d;
    border-radius: 7px;
    padding: 8px 10px;
  }
  .ev-line { margin-bottom: 4px; color: #cbd5e1; }
  .ev-line.warn { color: var(--amber); }
  .ev-line.error { color: var(--red); }
  #toast {
    position: fixed;
    bottom: 18px;
    right: 18px;
    background: #1e293b;
    border: 1px solid var(--accent);
    color: var(--text);
    padding: 10px 14px;
    border-radius: 8px;
    font-size: 12px;
    display: none;
    z-index: 99;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>tt-microscopy live</h1>
    <span id="stateBadge" class="badge">LIVE</span>
    <span id="roundBadge" class="badge round">Round 1 (Cold Pick)</span>
  </div>
  <div class="controls">
    <button id="btnPause" onclick="togglePause()">Pause</button>
    <button id="btnSmall" onclick="toggleSmallParticle()">&lt;100 kDa Denoise: OFF</button>
    <button onclick="triggerClass2D()">Run Class2D Now</button>
    <button class="primary" onclick="exportStar()">Export RELION STAR</button>
  </div>
</header>

<main>
  <section class="kpis">
    <div class="kpi">
      <div class="label">Throughput</div>
      <div class="val" id="kpiMoviesHr">0.0</div>
      <div class="sub">movies/hr (<span id="kpiMoviesDone">0</span> done)</div>
    </div>
    <div class="kpi">
      <div class="label">Particle Rate</div>
      <div class="val" id="kpiParticlesHr">0</div>
      <div class="sub">particles/hr (<span id="kpiParticlesTotal">0</span> QC)</div>
    </div>
    <div class="kpi">
      <div class="label">QC Pass Rate</div>
      <div class="val" id="kpiQcRate">100%</div>
      <div class="sub"><span id="kpiQcPass">0</span> pass / <span id="kpiQcFail">0</span> rejected</div>
    </div>
    <div class="kpi">
      <div class="label">Stage Queues</div>
      <div class="val" id="kpiQueues">0 / 0 / 0</div>
      <div class="sub">MC / CTF / Pick (staging: <span id="kpiStaging">0</span>)</div>
    </div>
    <div class="kpi">
      <div class="label">Latest 2D Classes</div>
      <div class="val" id="kpiClasses">0 / 0</div>
      <div class="sub">selected (mean score <span id="kpiClassScore">-</span>)</div>
    </div>
  </section>

  <section class="grid-2">
    <div class="card">
      <div class="card-head">
        <h2>Drift Trajectory &amp; Total Motion (A)</h2>
        <span class="muted" id="driftMeta">Waiting for movies...</span>
      </div>
      <canvas id="chartMotion" width="600" height="185"></canvas>
    </div>
    <div class="card">
      <div class="card-head">
        <h2>Defocus (um) &amp; CTF Max Resolution (A)</h2>
        <span class="muted" id="ctfMeta">Waiting for CTF...</span>
      </div>
      <canvas id="chartCtf" width="600" height="185"></canvas>
    </div>
  </section>

  <section class="card">
    <div class="card-head">
      <h2>Live 2D Class Average Gallery (ClassRanker v1.0)</h2>
      <span class="muted" id="galleryMeta">No Class2D round yet</span>
    </div>
    <div id="gallery" class="gallery"></div>
  </section>

  <section class="card">
    <div class="card-head">
      <h2>QuietBox 2 Blackhole Hardware &amp; Lane Partition</h2>
      <span class="muted" id="hwMode">-</span>
    </div>
    <div id="chipsGrid" class="chips-grid"></div>
  </section>

  <section class="grid-2">
    <div class="card">
      <div class="card-head">
        <h2>Recent Micrographs</h2>
        <span class="muted" id="watchPath">-</span>
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr><th>Movie</th><th>Status</th><th>Motion (A)</th><th>Defocus (um)</th><th>CTF (A)</th><th>Ice</th><th>Particles</th><th>QC</th></tr>
          </thead>
          <tbody id="moviesTbody"></tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <div class="card-head">
        <h2>Live Event Stream</h2>
        <span class="muted" id="uptimeMeta">0 s</span>
      </div>
      <div id="eventsBox" class="events"></div>
    </div>
  </section>
</main>

<div id="toast"></div>

<script>
let currentPaused = false;
let currentSmall = false;

function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.style.display = 'block';
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { t.style.display = 'none'; }, 3500);
}

async function postJson(url, body) {
  const r = await fetch(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body || {})
  });
  return r.json();
}

async function togglePause() {
  const res = await postJson('/api/control', {action: currentPaused ? 'resume' : 'pause'});
  showToast(res.paused ? 'Streaming paused' : 'Streaming resumed');
  refreshAll();
}

async function toggleSmallParticle() {
  const res = await postJson('/api/control', {action: 'set_small_particle', enabled: !currentSmall});
  showToast(res.small_particle ? '<100 kDa denoise preset enabled' : '<100 kDa denoise preset disabled');
  refreshAll();
}

async function triggerClass2D() {
  await postJson('/api/control', {action: 'trigger_class2d'});
  showToast('Class2D round triggered');
}

async function exportStar() {
  const res = await postJson('/api/export-star', {});
  showToast('Exported STAR files: ' + (res.num_micrographs || 0) + ' mics, ' + (res.num_particles || 0) + ' ptcls');
}

function drawMotionChart(motions, latestDrift) {
  const c = document.getElementById('chartMotion');
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  const pad = 28;
  const midX = Math.floor(c.width * 0.62);

  // Left: bar/line of total motion across recent movies
  ctx.fillStyle = '#8fa1be';
  ctx.font = '11px sans-serif';
  ctx.fillText('Total Motion (A)', 10, 15);
  if (motions && motions.length) {
    const maxM = Math.max(20, ...motions);
    const plotW = midX - pad - 14;
    const plotH = c.height - 42;
    const step = Math.max(2, plotW / Math.max(1, motions.length));
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2;
    ctx.beginPath();
    motions.slice().reverse().forEach((v, i) => {
      const x = pad + i * step;
      const y = c.height - 18 - (v / maxM) * plotH;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.fillStyle = '#94a3b8';
    ctx.fillText(maxM.toFixed(0) + 'A', 4, 30);
    ctx.fillText('0A', 10, c.height - 14);
  } else {
    ctx.fillStyle = '#475569';
    ctx.fillText('No motion data yet', 40, 95);
  }

  // Right: latest movie frame-by-frame drift trajectory
  ctx.strokeStyle = '#1d283d';
  ctx.beginPath(); ctx.moveTo(midX, 10); ctx.lineTo(midX, c.height - 10); ctx.stroke();
  ctx.fillStyle = '#8fa1be';
  ctx.fillText('Latest Drift (dx, dy)', midX + 12, 15);
  if (latestDrift && latestDrift.trajectory && latestDrift.trajectory.length) {
    const pts = latestDrift.trajectory;
    const cx = midX + (c.width - midX) / 2;
    const cy = c.height / 2 + 8;
    const maxAbs = Math.max(2, ...pts.flatMap(p => [Math.abs(p[0]), Math.abs(p[1])]));
    const scale = Math.min((c.width - midX) * 0.38, (c.height - 46) * 0.42) / maxAbs;
    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((p, i) => {
      const x = cx + p[0] * scale;
      const y = cy - p[1] * scale;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.fillStyle = '#fbbf24';
    ctx.beginPath(); ctx.arc(cx, cy, 3, 0, Math.PI * 2); ctx.fill();
  }
}

function drawHistogram(ctx, values, x0, w, h, title, color, unit) {
  ctx.fillStyle = '#8fa1be';
  ctx.font = '11px sans-serif';
  ctx.fillText(title, x0 + 8, 15);
  if (!values || !values.length) {
    ctx.fillStyle = '#475569';
    ctx.fillText('No data yet', x0 + 24, 95);
    return;
  }
  const bins = 10;
  const lo = Math.min(...values);
  const hi = Math.max(lo + 0.1, ...values);
  const counts = new Array(bins).fill(0);
  values.forEach(v => {
    let b = Math.floor(((v - lo) / (hi - lo)) * (bins - 1));
    b = Math.max(0, Math.min(bins - 1, b));
    counts[b]++;
  });
  const maxC = Math.max(1, ...counts);
  const padL = 10, padR = 10, plotW = w - padL - padR, plotH = h - 46;
  const bw = plotW / bins;
  ctx.fillStyle = color;
  counts.forEach((cnt, i) => {
    const bh = (cnt / maxC) * plotH;
    ctx.fillRect(x0 + padL + i * bw + 2, h - 22 - bh, Math.max(2, bw - 4), bh);
  });
  ctx.fillStyle = '#94a3b8';
  ctx.fillText(lo.toFixed(1) + unit, x0 + padL, h - 7);
  ctx.fillText(hi.toFixed(1) + unit, x0 + w - 42, h - 7);
}

function drawCtfChart(defocusUm, ctfResA) {
  const c = document.getElementById('chartCtf');
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  const half = Math.floor(c.width / 2);
  drawHistogram(ctx, defocusUm, 0, half - 4, c.height, 'Defocus Distribution (um)', '#a78bfa', 'um');
  ctx.strokeStyle = '#1d283d';
  ctx.beginPath(); ctx.moveTo(half, 10); ctx.lineTo(half, c.height - 10); ctx.stroke();
  drawHistogram(ctx, ctfResA, half + 4, half - 4, c.height, 'CTF Fit Resolution (A)', '#34d399', 'A');
}

function renderStatus(d) {
  const s = d.session || {};
  const tp = d.throughput || {};
  const q = d.queues || {};
  const st = d.stats || {};
  currentPaused = !!s.paused;
  currentSmall = !!s.small_particle;

  const badge = document.getElementById('stateBadge');
  badge.textContent = currentPaused ? 'PAUSED' : 'LIVE';
  badge.className = 'badge' + (currentPaused ? ' paused' : '');
  document.getElementById('btnPause').textContent = currentPaused ? 'Resume' : 'Pause';

  const rBadge = document.getElementById('roundBadge');
  const pr = s.pick_round || 1;
  rBadge.textContent = pr === 1 ? 'Round 1 (Cold Pick)' : ('Round ' + pr + ' (Refined Loop)');

  const btnSmall = document.getElementById('btnSmall');
  btnSmall.textContent = '<100 kDa Denoise: ' + (currentSmall ? 'ON' : 'OFF');
  btnSmall.className = currentSmall ? 'active' : '';

  document.getElementById('kpiMoviesHr').textContent = (tp.movies_per_hour || 0).toFixed(1);
  document.getElementById('kpiMoviesDone').textContent = st.done_movies || 0;
  document.getElementById('kpiParticlesHr').textContent = Math.round(tp.particles_per_hour || 0).toLocaleString();
  document.getElementById('kpiParticlesTotal').textContent = (st.qc_particles || 0).toLocaleString();
  document.getElementById('kpiQcRate').textContent = (st.qc_pass_rate_pct ?? 100).toFixed(1) + '%';
  document.getElementById('kpiQcPass').textContent = st.qc_pass_movies || 0;
  document.getElementById('kpiQcFail').textContent = st.qc_fail_movies || 0;
  document.getElementById('kpiQueues').textContent = [q.motioncorr || 0, q.ctf || 0, q.pick || 0].join(' / ');
  document.getElementById('kpiStaging').textContent = q.pending_stability || 0;
  document.getElementById('watchPath').textContent = s.watch_dir || '-';
  document.getElementById('uptimeMeta').textContent = 'uptime ' + (s.uptime_s || 0) + ' s';

  const rounds = d.class2d_rounds || [];
  if (rounds.length) {
    const last = rounds[rounds.length - 1];
    document.getElementById('kpiClasses').textContent = (last.num_selected_classes || 0) + ' / ' + (last.num_classes || 0);
    document.getElementById('kpiClassScore').textContent = last.mean_selected_score != null ? last.mean_selected_score.toFixed(2) : '-';
  }

  const dist = d.qc_distributions || {};
  drawMotionChart(dist.total_motion_a || [], dist.latest_drift);
  drawCtfChart(dist.defocus_um || [], dist.ctf_res_a || []);
  document.getElementById('driftMeta').textContent = dist.latest_drift ? ('latest: ' + dist.latest_drift.movie_id) : 'Waiting for movies...';
  document.getElementById('ctfMeta').textContent = (dist.defocus_um || []).length + ' micrographs measured';

  // Hardware panel
  const hw = d.hardware || {};
  document.getElementById('hwMode').textContent = 'Scheduler: ' + (hw.mode || 'cpu-only');
  const chipsGrid = document.getElementById('chipsGrid');
  const chips = hw.chips || [];
  if (!chips.length) {
    chipsGrid.innerHTML = '<div class="muted">Running in CPU-only mode (no Blackhole chips assigned)</div>';
  } else {
    chipsGrid.innerHTML = chips.map(c => {
      const clk = c.aiclk_mhz != null ? (c.aiclk_mhz + ' MHz') : 'n/a';
      const clkColor = c.aiclk_mhz == null ? '#8fa1be' : (c.aiclk_healthy ? '#34d399' : '#fbbf24');
      const temp = c.temp_c != null ? (c.temp_c + ' C') : '-';
      const state = c.busy ? ('ACTIVE: ' + c.active_stage) : 'idle';
      return '<div class="chip-card">'
        + '<div class="chip-top"><span>Blackhole Chip ' + c.chip + '</span><span style="color:' + clkColor + '">' + clk + '</span></div>'
        + '<div class="chip-meta">Lane: ' + c.role + ' &middot; ' + state + ' &middot; Temp: ' + temp + '</div>'
        + '<div class="bar-bg"><div class="bar-fill" style="width:' + (c.utilization_pct || 0) + '%"></div></div>'
        + '</div>';
    }).join('');
  }

  // Events
  const evBox = document.getElementById('eventsBox');
  const evs = d.events || [];
  evBox.innerHTML = evs.slice().reverse().map(e => {
    const ts = new Date(e.ts * 1000).toTimeString().slice(0, 8);
    return '<div class="ev-line ' + e.level + '">[' + ts + '] [' + e.stage + '] ' + e.message + '</div>';
  }).join('');
}

async function refreshGalleryAndMovies() {
  const [clsRes, movRes] = await Promise.all([fetch('/api/classes'), fetch('/api/movies')]);
  const clsData = await clsRes.json();
  const movData = await movRes.json();

  const gal = document.getElementById('gallery');
  const meta = document.getElementById('galleryMeta');
  if (!clsData.classes || !clsData.classes.length) {
    meta.textContent = 'Waiting for Class2D particle threshold...';
    gal.innerHTML = '<div class="muted">2D class averages appear automatically once enough particles accumulate.</div>';
  } else {
    meta.textContent = 'Round ' + clsData.round_num + ' (' + clsData.num_selected_classes + '/' + clsData.num_classes + ' selected, ' + clsData.num_selected_particles + ' particles)';
    gal.innerHTML = clsData.classes.map(c => {
      const img = c.image_data_url ? '<img src="' + c.image_data_url + '" alt="class ' + c.class_id + '">' : '';
      return '<div class="cls-tile' + (c.selected ? ' selected' : '') + '">'
        + img
        + '<div class="cls-score">#' + c.class_id + ' &middot; ' + Number(c.score).toFixed(2) + '</div>'
        + '<div class="cls-sub">' + c.particle_count + ' ptcls &middot; ' + c.resolution_a + ' A</div>'
        + '</div>';
    }).join('');
  }

  const tbody = document.getElementById('moviesTbody');
  const movies = (movData.movies || []).slice(0, 20);
  tbody.innerHTML = movies.map(m => {
    const df = (m.defocus_u_a != null && m.defocus_v_a != null) ? (((m.defocus_u_a + m.defocus_v_a) / 20000).toFixed(2)) : '-';
    const qcHtml = m.qc_pass === true ? '<span class="pill-ok">PASS</span>'
      : (m.qc_pass === false ? '<span class="pill-fail">REJECT</span>' : '-');
    return '<tr>'
      + '<td>' + m.movie_id + '</td>'
      + '<td>' + m.status + '</td>'
      + '<td>' + (m.total_motion_a != null ? m.total_motion_a.toFixed(1) : '-') + '</td>'
      + '<td>' + df + '</td>'
      + '<td>' + (m.ctf_max_res_a != null ? m.ctf_max_res_a.toFixed(2) : '-') + '</td>'
      + '<td>' + (m.ice_score != null ? m.ice_score.toFixed(2) : '-') + '</td>'
      + '<td>' + (m.num_particles || 0) + '</td>'
      + '<td>' + qcHtml + '</td>'
      + '</tr>';
  }).join('');
}

async function refreshAll() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    renderStatus(d);
    await refreshGalleryAndMovies();
  } catch (e) {}
}

refreshAll();
if (window.EventSource) {
  const es = new EventSource('/api/events');
  es.onmessage = (ev) => {
    try { renderStatus(JSON.parse(ev.data)); } catch (e) {}
  };
}
setInterval(refreshGalleryAndMovies, 3000);
</script>
</body>
</html>
"""
