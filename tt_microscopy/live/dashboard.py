"""Single-file embedded HTML/CSS/SVG dark-room live QC dashboard (zero npm/CDN dependencies)."""

from __future__ import annotations

DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>tt-microscopy live | Cryo-EM QC Dashboard</title>
<style>
  :root {
    --bg: #090d14;
    --surface: #111827;
    --elevated: #1a2436;
    --elevated-2: #223049;
    --border: #24324a;
    --text: #e5edf8;
    --muted: #8da0bc;
    --pass: #2dd4bf;
    --warn: #f59e0b;
    --fail: #f87171;
    --accent: #38bdf8;
    --denoise: #a78bfa;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 13px;
    line-height: 1.4;
    -webkit-font-smoothing: antialiased;
  }
  body.is-paused header.topbar {
    border-top: 3px solid var(--warn);
  }
  .num {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
  }

  /* ZONE 1: Sticky Session Header */
  header.topbar {
    position: sticky;
    top: 0;
    z-index: 40;
    min-height: 56px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px 14px;
    padding: 8px 18px;
    background: rgba(17, 24, 39, 0.96);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
  }
  .brand-group {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px 10px;
  }
  .brand-title {
    margin: 0;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 0.2px;
    color: var(--text);
  }
  .brand-title span {
    color: var(--accent);
    font-weight: 600;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.4px;
    text-transform: uppercase;
    border: 1px solid var(--border);
    background: var(--elevated);
    color: var(--muted);
    white-space: nowrap;
  }
  .pill .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: currentColor;
  }
  .pill.live { background: rgba(45, 212, 191, 0.14); color: var(--pass); border-color: rgba(45, 212, 191, 0.4); }
  .pill.paused { background: rgba(245, 158, 11, 0.15); color: var(--warn); border-color: rgba(245, 158, 11, 0.45); }
  .pill.verdict-pass { background: rgba(45, 212, 191, 0.14); color: var(--pass); border-color: rgba(45, 212, 191, 0.45); }
  .pill.verdict-warn { background: rgba(245, 158, 11, 0.16); color: var(--warn); border-color: rgba(245, 158, 11, 0.5); }
  .pill.verdict-fail { background: rgba(248, 113, 113, 0.18); color: var(--fail); border-color: rgba(248, 113, 113, 0.55); }
  .pill.round { background: rgba(56, 189, 248, 0.14); color: var(--accent); border-color: rgba(56, 189, 248, 0.4); }

  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 7px;
  }
  button {
    font-family: inherit;
    background: var(--elevated);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.12s, border-color 0.12s, color 0.12s;
    white-space: nowrap;
  }
  button:hover:not(:disabled) { background: var(--elevated-2); border-color: var(--accent); }
  button:disabled { opacity: 0.42; cursor: not-allowed; }
  button.primary { background: #0284c7; border-color: var(--accent); color: #fff; }
  button.primary:hover:not(:disabled) { background: #0369a1; }
  button.active { background: rgba(56, 189, 248, 0.18); border-color: var(--accent); color: #e0f2fe; }
  button.denoise-on { background: rgba(167, 139, 250, 0.22); border-color: var(--denoise); color: #ede9fe; }
  button.btn-keep.active { background: rgba(45, 212, 191, 0.2); border-color: var(--pass); color: var(--pass); }
  button.btn-reject.active { background: rgba(248, 113, 113, 0.2); border-color: var(--fail); color: var(--fail); }
  button.sm { padding: 4px 8px; font-size: 11px; }

  main {
    max-width: 1560px;
    margin: 0 auto;
    padding: 12px 18px 28px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }

  /* Guided Banners */
  .banner {
    display: none;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 9px 14px;
    border-radius: 8px;
    border: 1px solid var(--border);
    font-size: 12px;
  }
  .banner.show { display: flex; flex-wrap: wrap; }
  .banner.warn { background: rgba(245, 158, 11, 0.12); border-color: rgba(245, 158, 11, 0.45); color: #fde68a; }
  .banner.fail { background: rgba(248, 113, 113, 0.14); border-color: rgba(248, 113, 113, 0.5); color: #fecaca; }
  .banner.info { background: rgba(56, 189, 248, 0.1); border-color: rgba(56, 189, 248, 0.35); color: #bae6fd; }
  .banner code {
    font-family: var(--mono);
    font-size: 11px;
    background: rgba(9, 13, 20, 0.65);
    padding: 2px 6px;
    border-radius: 4px;
    color: var(--text);
  }

  /* ZONE 2: KPI & Hardware Telemetry Strip */
  .strip-zone {
    display: grid;
    grid-template-columns: 1.35fr 1fr;
    gap: 12px;
  }
  @media (max-width: 1279px) {
    .strip-zone { grid-template-columns: 1fr; }
  }
  .kpi-row {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 8px;
  }
  @media (max-width: 900px) {
    .kpi-row { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  .kpi-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 11px;
    min-width: 0;
  }
  .kpi-label {
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.6px;
    text-transform: uppercase;
    color: var(--muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .kpi-val {
    font-size: clamp(16px, 1.35vw, 20px);
    font-weight: 700;
    margin-top: 2px;
    color: var(--text);
    white-space: nowrap;
  }
  .kpi-sub {
    font-size: 11px;
    color: var(--muted);
    margin-top: 2px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  .hw-panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 11px;
    display: flex;
    flex-direction: column;
    gap: 7px;
  }
  .hw-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }
  .hw-title {
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.6px;
    text-transform: uppercase;
    color: var(--muted);
  }
  .queues-inline {
    display: flex;
    gap: 8px;
    font-size: 11px;
    color: var(--muted);
  }
  .queues-inline b { color: var(--text); }
  .chips-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(115px, 1fr));
    gap: 7px;
  }
  .chip-card {
    background: var(--elevated);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 8px;
  }
  .chip-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 4px;
    font-size: 11px;
    font-weight: 700;
  }
  .clk-ok { color: var(--pass); }
  .clk-warn { color: var(--warn); }
  .clk-fail { color: var(--fail); }
  .chip-meta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    font-size: 10px;
    color: var(--muted);
    margin-top: 2px;
  }
  .chip-role {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .chip-temp {
    flex-shrink: 0;
  }
  .util-track {
    height: 4px;
    border-radius: 999px;
    background: #0b111e;
    overflow: hidden;
    margin-top: 5px;
  }
  .util-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--accent), var(--pass));
  }

  /* Generic Panel */
  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 12px 14px;
    min-width: 0;
  }
  .panel-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 10px;
  }
  .panel-title {
    margin: 0;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: var(--muted);
  }

  /* ZONE 3: Split Interactive Workspace (60/40 on >= 1280px) */
  .workspace {
    display: grid;
    grid-template-columns: minmax(0, 1.45fr) minmax(0, 1fr);
    gap: 12px;
    align-items: start;
  }
  @media (max-width: 1279px) {
    .workspace { grid-template-columns: 1fr; }
  }

  .tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }
  .tab-btn {
    padding: 5px 9px;
    font-size: 11px;
    border-radius: 6px;
  }
  .scatter-wrap {
    position: relative;
    background: #0b101b;
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px;
    margin-top: 8px;
  }
  .scatter-svg {
    width: 100%;
    height: 270px;
    display: block;
    user-select: none;
  }
  .scatter-tooltip {
    position: absolute;
    pointer-events: none;
    z-index: 20;
    display: none;
    max-width: 260px;
    background: rgba(9, 13, 20, 0.96);
    border: 1px solid var(--accent);
    border-radius: 6px;
    padding: 7px 9px;
    font-size: 11px;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.55);
  }
  .scatter-tooltip .tt-id { font-weight: 700; color: var(--text); margin-bottom: 3px; word-break: break-all; }
  .scatter-tooltip .tt-val { color: var(--accent); margin-bottom: 3px; }
  .scatter-tooltip .tt-why { color: var(--fail); }
  .scatter-tooltip .tt-ok { color: var(--pass); }

  .curation-controls {
    margin-top: 10px;
    background: var(--elevated);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .bound-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
  }
  @media (max-width: 720px) {
    .bound-grid { grid-template-columns: 1fr; }
  }
  .bound-box {
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .bound-row {
    display: flex;
    align-items: center;
    gap: 6px;
  }
  .bound-row label {
    font-size: 11px;
    color: var(--muted);
    min-width: 58px;
    font-weight: 600;
  }
  input[type="number"], input[type="text"], select {
    background: #0b101b;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 4px 7px;
    font-size: 12px;
    font-family: var(--mono);
  }
  input[type="number"] { width: 92px; }
  input[type="range"] {
    width: 100%;
    accent-color: var(--accent);
    cursor: pointer;
  }
  .curation-footer {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding-top: 6px;
    border-top: 1px solid var(--border);
  }
  .preview-stat {
    font-size: 12px;
    color: var(--text);
  }
  .preview-stat b { color: var(--pass); }

  /* Inspector (Right of Zone 3) */
  .inspector-toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    margin-bottom: 8px;
  }
  .inspector-stage {
    position: relative;
    width: 100%;
    aspect-ratio: 4 / 3;
    max-height: 330px;
    background: #05080d;
    border: 1px solid var(--border);
    border-radius: 7px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .inspector-canvas-box {
    position: relative;
    width: 100%;
    height: 100%;
    display: flex;
    align-items: center;
    justify-content: center;
    transform-origin: center center;
    transition: transform 0.12s ease-out;
  }
  .inspector-img {
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    display: block;
    user-select: none;
  }
  .inspector-img.contrast-high { filter: contrast(1.55) brightness(1.04); }
  .inspector-img.contrast-invert { filter: invert(1) contrast(1.2); }
  .picks-overlay {
    position: absolute;
    pointer-events: none;
    display: none;
  }
  .scale-bar {
    position: absolute;
    left: 10px;
    bottom: 10px;
    background: rgba(9, 13, 20, 0.78);
    border: 1px solid rgba(141, 160, 188, 0.35);
    border-radius: 4px;
    padding: 2px 7px;
    font-size: 10px;
    color: var(--text);
    pointer-events: none;
  }
  .inspector-empty {
    color: var(--muted);
    text-align: center;
    padding: 20px;
    font-size: 12px;
  }
  .inspector-metrics {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 6px;
    margin-top: 8px;
  }
  .im-cell {
    background: var(--elevated);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 8px;
  }
  .im-cell .k { font-size: 10px; color: var(--muted); text-transform: uppercase; }
  .im-cell .v { font-size: 12px; font-weight: 700; color: var(--text); margin-top: 1px; }

  .reason-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin-top: 8px;
    min-height: 22px;
  }
  .chip-tag {
    display: inline-flex;
    align-items: center;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
  }
  .chip-tag.pass { background: rgba(45, 212, 191, 0.14); color: var(--pass); border: 1px solid rgba(45, 212, 191, 0.35); }
  .chip-tag.fail { background: rgba(248, 113, 113, 0.15); color: var(--fail); border: 1px solid rgba(248, 113, 113, 0.4); }
  .chip-tag.override { background: rgba(56, 189, 248, 0.16); color: var(--accent); border: 1px solid rgba(56, 189, 248, 0.45); }
  .chip-tag.warn { background: rgba(245, 158, 11, 0.16); color: var(--warn); border: 1px solid rgba(245, 158, 11, 0.45); }

  .inspector-actions {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-top: 8px;
    padding-top: 8px;
    border-top: 1px solid var(--border);
  }
  .kbd-bar {
    font-size: 10px;
    color: var(--muted);
    margin-top: 6px;
  }
  .kbd-bar kbd {
    font-family: var(--mono);
    background: var(--elevated);
    border: 1px solid var(--border);
    border-radius: 3px;
    padding: 1px 4px;
    color: var(--text);
  }

  /* ZONE 4: Live 2D Class Gallery */
  .gallery-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
  }
  .score-slider-wrap {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: var(--elevated);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 4px 9px;
    font-size: 11px;
  }
  .score-slider-wrap input[type="range"] { width: 100px; }
  .gallery-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(122px, 1fr));
    gap: 9px;
  }
  .cls-tile {
    background: var(--elevated);
    border: 2px solid var(--border);
    border-radius: 8px;
    padding: 6px;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.12s, transform 0.1s;
    user-select: none;
  }
  .cls-tile:hover { border-color: var(--accent); transform: translateY(-1px); }
  .cls-tile.selected { border-color: var(--pass); box-shadow: 0 0 0 1px rgba(45, 212, 191, 0.28); }
  .cls-tile img {
    width: 100%;
    aspect-ratio: 1 / 1;
    object-fit: contain;
    background: #05080d;
    border-radius: 4px;
    display: block;
  }
  .cls-score {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11px;
    font-weight: 700;
    margin-top: 5px;
  }
  .cls-meta {
    font-size: 10px;
    color: var(--muted);
    margin-top: 2px;
    white-space: nowrap;
  }

  /* ZONE 5: Recent Exposures Table & Event Log */
  .table-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  .table-wrap {
    overflow-x: auto;
    max-height: 290px;
    overflow-y: auto;
    border: 1px solid var(--border);
    border-radius: 7px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
  }
  thead th {
    position: sticky;
    top: 0;
    z-index: 5;
    background: var(--elevated);
    color: var(--muted);
    text-align: left;
    font-size: 10px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    padding: 7px 9px;
    border-bottom: 1px solid var(--border);
  }
  tbody td {
    padding: 6px 9px;
    border-bottom: 1px solid rgba(36, 50, 74, 0.55);
    vertical-align: middle;
  }
  tbody tr { cursor: pointer; }
  tbody tr:hover { background: rgba(56, 189, 248, 0.08); }
  tbody tr.row-selected { background: rgba(56, 189, 248, 0.16); }

  details.event-drawer {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 9px 14px;
  }
  details.event-drawer summary {
    cursor: pointer;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: var(--muted);
    user-select: none;
  }
  .events-list {
    margin-top: 8px;
    max-height: 180px;
    overflow-y: auto;
    font-family: var(--mono);
    font-size: 11px;
  }
  .ev-row {
    padding: 3px 0;
    border-bottom: 1px solid rgba(36, 50, 74, 0.45);
  }
  .ev-row.warn { color: var(--warn); }
  .ev-row.error { color: var(--fail); }

  .toast {
    position: fixed;
    right: 18px;
    bottom: 18px;
    z-index: 60;
    background: var(--elevated);
    border: 1px solid var(--accent);
    color: var(--text);
    padding: 9px 14px;
    border-radius: 8px;
    font-size: 12px;
    display: none;
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.55);
  }
</style>
</head>
<body>

<!-- ZONE 1: STICKY SESSION HEADER -->
<header class="topbar">
  <div class="brand-group">
    <h1 class="brand-title">tt-microscopy <span>live</span></h1>
    <span id="liveBadge" class="pill live"><span class="dot"></span>LIVE</span>
    <span id="verdictBadge" class="pill verdict-pass" title="Session health verdict"><span class="dot"></span>HEALTHY</span>
    <span id="roundBadge" class="pill round num">Round 1</span>
  </div>
  <div class="controls">
    <button id="btnPause" onclick="togglePause()">Pause</button>
    <button id="btnSmall" onclick="toggleSmallParticle()">&lt;100 kDa Denoise: OFF</button>
    <button id="btnClass2d" onclick="triggerClass2D()">Run Class2D</button>
    <button id="btnExport" class="primary" onclick="exportStar()">Export STAR (0 kept)</button>
  </div>
</header>

<main>
  <!-- GUIDED STATE BANNERS -->
  <div id="pausedBanner" class="banner warn">
    <span><strong>Ingestion paused:</strong> existing queues drained; click Resume to continue watching incoming movies.</span>
    <button class="sm primary" onclick="togglePause()">Resume Streaming</button>
  </div>
  <div id="aiclkBanner" class="banner fail">
    <span id="aiclkBannerText"><strong>Hardware clock warning:</strong> Blackhole chip AICLK below 1300 MHz.</span>
    <span>Check <code>tt-microscopy doctor --json</code> or <code>tt-smi -s</code></span>
  </div>
  <div id="waitingBanner" class="banner info">
    <span id="waitingBannerText">Waiting for first stable movie...</span>
    <span class="pill live" id="scanHeartbeat"><span class="dot"></span>Watcher active</span>
  </div>

  <!-- ZONE 2: KPI & HARDWARE TELEMETRY STRIP -->
  <section class="strip-zone">
    <div class="kpi-row">
      <div class="kpi-card">
        <div class="kpi-label">Throughput</div>
        <div class="kpi-val num" id="kpiMovHr">0.0</div>
        <div class="kpi-sub num" id="kpiMovSub">0 done / 0 total</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Particles</div>
        <div class="kpi-val num" id="kpiPart">0</div>
        <div class="kpi-sub num" id="kpiPartHr">0 /hr</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">QC Kept</div>
        <div class="kpi-val num" id="kpiQcPct">100%</div>
        <div class="kpi-sub num" id="kpiQcSub">0 kept / 0 rej</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Median CTF Fit</div>
        <div class="kpi-val num" id="kpiCtf">-</div>
        <div class="kpi-sub num" id="kpiDefocus">Defocus -</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">2D Classes</div>
        <div class="kpi-val num" id="kpiCls">0 / 0</div>
        <div class="kpi-sub num" id="kpiClsSub">No round yet</div>
      </div>
    </div>

    <div class="hw-panel">
      <div class="hw-head">
        <span class="hw-title" id="hwModeTitle">Blackhole Telemetry</span>
        <div class="queues-inline num">
          <span>Stab <b id="qStab">0</b></span>
          <span>MC <b id="qMc">0</b></span>
          <span>CTF <b id="qCtf">0</b></span>
          <span>Pick <b id="qPick">0</b></span>
          <span>C2D <b id="qC2d">idle</b></span>
        </div>
      </div>
      <div class="chips-grid" id="chipsGrid">
        <div class="chip-card"><div class="chip-meta">Loading hardware telemetry...</div></div>
      </div>
    </div>
  </section>

  <!-- ZONE 3: SPLIT INTERACTIVE WORKSPACE -->
  <section class="workspace">
    <!-- LEFT: Exposure QC & Curation -->
    <div class="panel">
      <div class="panel-head">
        <h2 class="panel-title">Exposure QC &amp; Curation</h2>
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <span id="outlierBadge" class="chip-tag warn" style="display:none;">0 outliers</span>
          <button id="btnScaleP98" class="sm active" onclick="setScaleMode('p98')">Robust p98</button>
          <button id="btnScaleFull" class="sm" onclick="setScaleMode('full')">Full Range</button>
        </div>
      </div>

      <div class="tabs" id="metricTabs">
        <button class="tab-btn active" data-metric="ctf" onclick="selectMetric('ctf')">CTF Fit (A)</button>
        <button class="tab-btn" data-metric="defocus" onclick="selectMetric('defocus')">Defocus (um)</button>
        <button class="tab-btn" data-metric="motion" onclick="selectMetric('motion')">Motion (A)</button>
        <button class="tab-btn" data-metric="ice" onclick="selectMetric('ice')">Ice Score</button>
        <button class="tab-btn" data-metric="astig" onclick="selectMetric('astig')">Astigmatism (A)</button>
      </div>

      <div class="scatter-wrap" id="scatterWrap">
        <svg id="scatterSvg" class="scatter-svg" viewBox="0 0 680 270" preserveAspectRatio="none"></svg>
        <div id="scatterTooltip" class="scatter-tooltip"></div>
      </div>

      <div class="curation-controls">
        <div class="bound-grid">
          <div class="bound-box">
            <div class="bound-row">
              <label for="minInput">Min cutoff</label>
              <input id="minInput" type="number" step="any" placeholder="none" oninput="onBoundInput('min')">
              <button class="sm" onclick="clearBound('min')" title="Clear lower bound (unbounded)">Clear</button>
            </div>
            <input id="minSlider" type="range" oninput="onBoundSlider('min')">
          </div>
          <div class="bound-box">
            <div class="bound-row">
              <label for="maxInput">Max cutoff</label>
              <input id="maxInput" type="number" step="any" placeholder="none" oninput="onBoundInput('max')">
              <button class="sm" onclick="clearBound('max')" title="Clear upper bound (unbounded)">Clear</button>
            </div>
            <input id="maxSlider" type="range" oninput="onBoundSlider('max')">
          </div>
        </div>
        <div class="curation-footer">
          <div class="preview-stat num" id="previewStat">Preview: Keeps <b>0 / 0</b> (100%)</div>
          <div style="display:flex;gap:6px;">
            <button class="sm" onclick="resetDraftCutoffs()">Reset Draft</button>
            <button class="sm primary" id="btnApplyCutoffs" onclick="applyCutoffs()">Apply Cutoffs</button>
          </div>
        </div>
      </div>
    </div>

    <!-- RIGHT: Micrograph Inspector -->
    <div class="panel">
      <div class="panel-head">
        <h2 class="panel-title" id="inspTitle">Micrograph Inspector</h2>
        <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;">
          <button id="btnAutoFollow" class="sm active" onclick="toggleAutoFollow()">Auto-follow: ON</button>
          <button class="sm" onclick="stepExposure(-1)" title="Previous exposure (k)">Prev</button>
          <button class="sm" onclick="stepExposure(1)" title="Next exposure (j)">Next</button>
        </div>
      </div>

      <div class="inspector-toolbar">
        <div style="display:flex;gap:4px;flex-wrap:wrap;">
          <button id="viewRaw" class="sm active" onclick="setViewMode('raw')">Raw</button>
          <button id="viewDenoised" class="sm" onclick="setViewMode('denoised')">Denoised</button>
          <button id="viewFft" class="sm" onclick="setViewMode('fft')">2D FFT</button>
        </div>
        <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
          <button id="btnPicks" class="sm active" onclick="togglePicks()">Picks (0)</button>
          <select id="zoomSelect" onchange="setZoom(this.value)" title="Zoom">
            <option value="1">1x</option>
            <option value="1.5">1.5x</option>
            <option value="2">2x</option>
            <option value="3">3x</option>
          </select>
          <select id="contrastSelect" onchange="setContrast(this.value)" title="Contrast">
            <option value="normal">Normal</option>
            <option value="high">High</option>
            <option value="invert">Invert</option>
          </select>
        </div>
      </div>

      <div class="inspector-stage" id="inspStage">
        <div class="inspector-canvas-box" id="inspBox">
          <img id="inspImg" class="inspector-img" alt="Micrograph preview" style="display:none;" onload="syncPicksOverlay()">
          <svg id="picksSvg" class="picks-overlay" viewBox="0 0 1000 1000" preserveAspectRatio="none"></svg>
          <div id="inspEmpty" class="inspector-empty">Select an exposure from the scatter plot or table to inspect Raw, Denoised, 2D FFT, and Topaz picks.</div>
        </div>
        <div id="scaleBar" class="scale-bar num" style="display:none;"></div>
      </div>

      <div class="inspector-metrics num">
        <div class="im-cell"><div class="k">CTF Fit</div><div class="v" id="imCtf">-</div></div>
        <div class="im-cell"><div class="k">Defocus</div><div class="v" id="imDef">-</div></div>
        <div class="im-cell"><div class="k">Motion</div><div class="v" id="imMot">-</div></div>
        <div class="im-cell"><div class="k">Ice Score</div><div class="v" id="imIce">-</div></div>
        <div class="im-cell"><div class="k">Astigmatism</div><div class="v" id="imAst">-</div></div>
        <div class="im-cell"><div class="k">Particles</div><div class="v" id="imPart">-</div></div>
      </div>

      <div class="reason-chips" id="inspReasons"></div>

      <div class="inspector-actions">
        <span class="num" style="font-size:11px;color:var(--muted);" id="inspStatusText">No exposure selected</span>
        <div style="display:flex;gap:5px;">
          <button id="btnForceKeep" class="sm btn-keep" onclick="setOverride('keep')">Force Keep</button>
          <button id="btnForceReject" class="sm btn-reject" onclick="setOverride('reject')">Force Reject</button>
          <button id="btnForceAuto" class="sm" onclick="setOverride('auto')">Auto</button>
        </div>
      </div>
      <div class="kbd-bar">
        Keys: <kbd>j</kbd>/<kbd>k</kbd> next/prev, <kbd>d</kbd> denoised, <kbd>p</kbd> picks, <kbd>f</kbd> 2D FFT, <kbd>x</kbd> override, <kbd>Space</kbd> auto-follow
      </div>
    </div>
  </section>

  <!-- ZONE 4: LIVE 2D CLASS GALLERY -->
  <section class="panel">
    <div class="panel-head">
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <h2 class="panel-title">Live 2D Class Gallery (ClassRanker v1.0)</h2>
        <span class="num" style="font-size:12px;color:var(--muted);" id="gallerySummary">Waiting for first Class2D round</span>
      </div>
      <div class="gallery-controls">
        <div class="score-slider-wrap">
          <span>Min Score</span>
          <input id="classScoreSlider" type="range" min="0" max="1" step="0.02" value="0.50" oninput="onClassScoreInput(this.value)" onchange="applyClassScore(this.value)">
          <span class="num" id="classScoreVal">0.50</span>
        </div>
        <div style="display:flex;gap:4px;">
          <button id="sortScore" class="sm active" onclick="setClassSort('score')">Score</button>
          <button id="sortParticles" class="sm" onclick="setClassSort('particles')">Particles</button>
          <button id="sortResolution" class="sm" onclick="setClassSort('resolution')">Resolution</button>
        </div>
      </div>
    </div>
    <div id="galleryGrid" class="gallery-grid">
      <div style="color:var(--muted);font-size:12px;">2D class averages appear automatically once enough QC-passing particles are picked.</div>
    </div>
  </section>

  <!-- ZONE 5: RECENT EXPOSURES TABLE + COLLAPSIBLE EVENT LOG -->
  <section class="panel">
    <div class="panel-head">
      <h2 class="panel-title">Exposures</h2>
      <div class="table-controls">
        <button id="fltAll" class="sm active" onclick="setTableFilter('all')">All</button>
        <button id="fltKept" class="sm" onclick="setTableFilter('kept')">Kept</button>
        <button id="fltRejected" class="sm" onclick="setTableFilter('rejected')">Rejected</button>
        <button id="fltFailed" class="sm" onclick="setTableFilter('failed')">Failed</button>
        <input id="searchBox" type="text" placeholder="Filter movie ID..." oninput="renderTable()">
      </div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Movie</th>
            <th>Status</th>
            <th>CTF Fit</th>
            <th>Defocus</th>
            <th>Motion</th>
            <th>Ice</th>
            <th>Particles</th>
            <th>QC Reasons</th>
          </tr>
        </thead>
        <tbody id="expTableBody">
          <tr><td colspan="8" style="color:var(--muted);padding:12px;">No exposures recorded yet.</td></tr>
        </tbody>
      </table>
    </div>
  </section>

  <details class="event-drawer">
    <summary>Session Event Log (<span id="eventCount" class="num">0</span>)</summary>
    <div class="events-list" id="eventsList"></div>
  </details>
</main>

<div id="toast" class="toast"></div>

<script>
const METRICS = {
  ctf: {
    label: "CTF Fit",
    unit: "A",
    minKey: "min_ctf_res_a",
    maxKey: "max_ctf_res_a",
    sliderMin: 1.5,
    sliderMax: 15.0,
    step: 0.1,
    factor: 1.0,
    getter: m => m.ctf_max_res_a,
    fmt: v => v == null ? "-" : v.toFixed(2) + " A"
  },
  defocus: {
    label: "Defocus",
    unit: "um",
    minKey: "defocus_min_a",
    maxKey: "defocus_max_a",
    sliderMin: 0.0,
    sliderMax: 6.0,
    step: 0.05,
    factor: 10000.0, // stored in Angstrom, edited in um
    getter: m => (m.defocus_u_a != null && m.defocus_v_a != null) ? 0.5 * (m.defocus_u_a + m.defocus_v_a) / 10000.0 : null,
    fmt: v => v == null ? "-" : v.toFixed(2) + " um"
  },
  motion: {
    label: "Motion",
    unit: "A",
    minKey: "min_total_motion_a",
    maxKey: "max_total_motion_a",
    sliderMin: 0.0,
    sliderMax: 250.0,
    step: 1.0,
    factor: 1.0,
    getter: m => m.total_motion_a,
    fmt: v => v == null ? "-" : v.toFixed(1) + " A"
  },
  ice: {
    label: "Ice Score",
    unit: "",
    minKey: "min_ice_score",
    maxKey: "max_ice_score",
    sliderMin: 0.0,
    sliderMax: 3.0,
    step: 0.05,
    factor: 1.0,
    getter: m => m.ice_score,
    fmt: v => v == null ? "-" : v.toFixed(2)
  },
  astig: {
    label: "Astigmatism",
    unit: "A",
    minKey: "min_astigmatism_a",
    maxKey: "max_astigmatism_a",
    sliderMin: 0.0,
    sliderMax: 2500.0,
    step: 25.0,
    factor: 1.0,
    getter: m => m.astigmatism_a,
    fmt: v => v == null ? "-" : Math.round(v) + " A"
  }
};

const state = {
  snap: null,
  verdict: null,
  exposures: [],
  gallery: null,
  activeMetric: "ctf",
  scaleMode: "p98",
  draftCriteria: null,
  criteriaDirty: false,
  selectedMovieId: null,
  autoFollow: true,
  viewMode: "raw",
  showPicks: true,
  zoom: 1,
  contrast: "normal",
  currentPicks: { movie_id: null, width: 0, height: 0, picks: [] },
  tableFilter: "all",
  classSort: "score",
  lastGalleryRound: -1
};

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { el.style.display = "none"; }, 3400);
}

function median(arr) {
  if (!arr.length) return null;
  const s = arr.slice().sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
}

function percentile(arr, p) {
  if (!arr.length) return 0;
  const s = arr.slice().sort((a, b) => a - b);
  const idx = Math.min(s.length - 1, Math.max(0, Math.floor((p / 100.0) * (s.length - 1))));
  return s[idx];
}

function evalDraftMovie(m, crit) {
  if (!crit) return !!m.qc_pass;
  if (m.qc_override === "keep") return true;
  if (m.qc_override === "reject") return false;
  if (m.total_motion_a != null) {
    if (crit.max_total_motion_a != null && m.total_motion_a > crit.max_total_motion_a) return false;
    if (crit.min_total_motion_a != null && m.total_motion_a < crit.min_total_motion_a) return false;
  }
  if (m.astigmatism_a != null) {
    if (crit.max_astigmatism_a != null && m.astigmatism_a > crit.max_astigmatism_a) return false;
    if (crit.min_astigmatism_a != null && m.astigmatism_a < crit.min_astigmatism_a) return false;
  }
  if (m.ctf_max_res_a != null) {
    if (crit.max_ctf_res_a != null && m.ctf_max_res_a > crit.max_ctf_res_a) return false;
    if (crit.min_ctf_res_a != null && m.ctf_max_res_a < crit.min_ctf_res_a) return false;
  }
  if (m.defocus_u_a != null && m.defocus_v_a != null) {
    const df = 0.5 * (m.defocus_u_a + m.defocus_v_a);
    if (crit.defocus_min_a != null && df < crit.defocus_min_a) return false;
    if (crit.defocus_max_a != null && df > crit.defocus_max_a) return false;
  }
  if (m.ice_score != null) {
    if (crit.max_ice_score != null && m.ice_score > crit.max_ice_score) return false;
    if (crit.min_ice_score != null && m.ice_score < crit.min_ice_score) return false;
  }
  return true;
}

async function apiJson(url, opts) {
  const res = await fetch(url, opts);
  return await res.json();
}

async function refreshAll() {
  try {
    const [snap, verd, expData] = await Promise.all([
      apiJson("/api/status"),
      apiJson("/api/qc-verdict"),
      apiJson("/api/exposures?status=all&limit=500")
    ]);
    state.snap = snap;
    state.verdict = verd;
    state.exposures = expData.exposures || [];
    if (!state.criteriaDirty && expData.qc_criteria) {
      state.draftCriteria = Object.assign({}, expData.qc_criteria);
    }
    renderHeaderAndBanners();
    renderKpisAndHardware();
    syncBoundInputs();
    renderScatter();
    renderTable();
    renderEvents();

    // Auto-select latest done exposure if auto-follow is enabled or nothing selected
    const doneList = state.exposures.filter(e => e.status === "done");
    if (doneList.length) {
      const latestId = doneList[0].movie_id;
      if (!state.selectedMovieId || (state.autoFollow && state.selectedMovieId !== latestId)) {
        selectExposure(latestId, false);
      } else {
        renderInspectorMeta();
      }
    }

    const rounds = snap.class2d_rounds || [];
    const latestRound = rounds.length ? rounds[rounds.length - 1].round_num : 0;
    if (latestRound !== state.lastGalleryRound || !state.gallery) {
      state.lastGalleryRound = latestRound;
      await refreshGallery();
    }
  } catch (err) {
    // Transient polling errors are ignored; next poll recovers
  }
}

async function refreshGallery() {
  try {
    state.gallery = await apiJson("/api/classes");
    renderGallery();
  } catch (err) {}
}

function renderHeaderAndBanners() {
  const snap = state.snap;
  if (!snap) return;
  const sess = snap.session || {};
  const stats = snap.stats || {};
  const paused = !!sess.paused;

  document.body.classList.toggle("is-paused", paused);
  const liveBadge = document.getElementById("liveBadge");
  liveBadge.className = "pill " + (paused ? "paused" : "live");
  liveBadge.innerHTML = '<span class="dot"></span>' + (paused ? "PAUSED" : "LIVE");
  document.getElementById("btnPause").textContent = paused ? "Resume" : "Pause";

  const smallBtn = document.getElementById("btnSmall");
  smallBtn.textContent = "<100 kDa Denoise: " + (sess.small_particle ? "ON" : "OFF");
  smallBtn.classList.toggle("denoise-on", !!sess.small_particle);

  document.getElementById("roundBadge").textContent = "Round " + (sess.pick_round || 1);
  document.getElementById("btnExport").textContent = "Export STAR (" + (stats.qc_pass_movies || 0) + " kept)";

  // Session Health Verdict pill
  const vb = document.getElementById("verdictBadge");
  const qv = (state.verdict && state.verdict.qc_verdict) ? state.verdict.qc_verdict : { status: "pass", summary: "Session healthy" };
  const vStatus = qv.status || "pass";
  const vText = vStatus === "fail" ? "ACTION REQUIRED" : (vStatus === "warn" ? "ATTENTION" : "HEALTHY");
  vb.className = "pill verdict-" + vStatus;
  vb.innerHTML = '<span class="dot"></span>' + vText;
  vb.title = qv.summary || vText;

  // Guided banners
  document.getElementById("pausedBanner").classList.toggle("show", paused);

  const chips = (snap.hardware && snap.hardware.chips) || [];
  const throttled = chips.filter(c => c.present && c.aiclk_mhz != null && c.aiclk_mhz < 1300);
  const aiclkBanner = document.getElementById("aiclkBanner");
  if (throttled.length) {
    const worst = throttled.reduce((a, b) => (a.aiclk_mhz < b.aiclk_mhz ? a : b));
    const isRed = worst.aiclk_mhz < 1200;
    aiclkBanner.className = "banner show " + (isRed ? "fail" : "warn");
    document.getElementById("aiclkBannerText").innerHTML =
      "<strong>Hardware clock " + (isRed ? "throttled" : "below 1300 MHz") + ":</strong> Chip " +
      esc(worst.chip) + " (" + esc(worst.role) + ") at <span class='num'>" + esc(worst.aiclk_mhz) + " MHz</span>.";
  } else {
    aiclkBanner.classList.remove("show");
  }

  const waitingBanner = document.getElementById("waitingBanner");
  if ((stats.total_movies || 0) === 0) {
    waitingBanner.classList.add("show");
    document.getElementById("waitingBannerText").innerHTML =
      "Waiting for first movie in <code>" + esc(sess.watch_dir || ".") +
      "</code> (supported: <code>.eer</code>, <code>.tif</code>, <code>.mrc</code>; stability window: <span class='num'>" +
      esc(sess.stable_seconds != null ? sess.stable_seconds : 2.0) + " s</span>)";
  } else {
    waitingBanner.classList.remove("show");
  }
}

function renderKpisAndHardware() {
  const snap = state.snap;
  if (!snap) return;
  const stats = snap.stats || {};
  const tp = snap.throughput || {};
  const dist = snap.qc_distributions || {};
  const rounds = snap.class2d_rounds || [];
  const q = snap.queues || {};

  document.getElementById("kpiMovHr").textContent = (tp.movies_per_hour || 0).toFixed(1) + " /hr";
  document.getElementById("kpiMovSub").textContent = (stats.done_movies || 0) + " done / " + (stats.total_movies || 0) + " total";
  document.getElementById("kpiPart").textContent = (stats.qc_particles || 0).toLocaleString();
  document.getElementById("kpiPartHr").textContent = Math.round(tp.particles_per_hour || 0).toLocaleString() + " /hr";

  const pct = stats.qc_pass_rate_pct != null ? Number(stats.qc_pass_rate_pct).toFixed(0) : "100";
  document.getElementById("kpiQcPct").textContent = pct + "%";
  document.getElementById("kpiQcSub").textContent = (stats.qc_pass_movies || 0) + " kept / " + (stats.qc_fail_movies || 0) + " rej";

  const medCtf = median(dist.ctf_res_a || []);
  const medDef = median(dist.defocus_um || []);
  document.getElementById("kpiCtf").textContent = medCtf != null ? medCtf.toFixed(2) + " A" : "-";
  document.getElementById("kpiDefocus").textContent = medDef != null ? "Defocus " + medDef.toFixed(2) + " um" : "Defocus -";

  const doneRounds = rounds.filter(r => r.status === "done");
  if (doneRounds.length) {
    const last = doneRounds[doneRounds.length - 1];
    document.getElementById("kpiCls").textContent = last.num_selected_classes + " / " + last.num_classes;
    document.getElementById("kpiClsSub").textContent = "R" + last.round_num + " mean " + (last.mean_selected_score || 0).toFixed(2);
  } else {
    document.getElementById("kpiCls").textContent = "0 / 0";
    document.getElementById("kpiClsSub").textContent = "No round yet";
  }

  document.getElementById("qStab").textContent = q.pending_stability || 0;
  document.getElementById("qMc").textContent = q.motioncorr || 0;
  document.getElementById("qCtf").textContent = q.ctf || 0;
  document.getElementById("qPick").textContent = q.pick || 0;
  document.getElementById("qC2d").textContent = q.class2d_running ? "running" : "idle";

  const hw = snap.hardware || {};
  const chips = hw.chips || [];
  document.getElementById("hwModeTitle").textContent = "Blackhole Telemetry (" + (hw.mode || "cpu-only") + ")";
  const grid = document.getElementById("chipsGrid");
  if (!chips.length) {
    grid.innerHTML = '<div class="chip-card"><div class="chip-top"><span>CPU Mode</span><span class="clk-ok num">Host</span></div><div class="chip-meta">No Tenstorrent chips assigned</div></div>';
    return;
  }
  grid.innerHTML = chips.map(c => {
    const clk = c.aiclk_mhz;
    let clkCls = "clk-ok";
    let clkText = clk != null ? clk + " MHz" : (c.present ? "n/a" : "offline");
    if (clk != null) {
      if (clk < 1200) clkCls = "clk-fail";
      else if (clk < 1300) clkCls = "clk-warn";
    } else if (!c.present) {
      clkCls = "clk-warn";
    }
    const temp = c.temp_c != null ? c.temp_c + " C" : "-";
    const util = Math.max(0, Math.min(100, Number(c.utilization_pct || 0)));
    return (
      '<div class="chip-card">' +
      '<div class="chip-top"><span class="num">Chip ' + esc(c.chip) + '</span><span class="num ' + clkCls + '">' + esc(clkText) + '</span></div>' +
      '<div class="chip-meta"><span class="chip-role" title="' + esc(c.role) + '">' + esc(c.role) + '</span><span class="chip-temp num">' + esc(temp) + '</span></div>' +
      '<div class="util-track"><div class="util-fill" style="width:' + util + '%"></div></div>' +
      '</div>'
    );
  }).join("");
}

function selectMetric(key) {
  state.activeMetric = key;
  document.querySelectorAll("#metricTabs .tab-btn").forEach(btn => {
    btn.classList.toggle("active", btn.getAttribute("data-metric") === key);
  });
  syncBoundInputs();
  renderScatter();
}

function setScaleMode(mode) {
  state.scaleMode = mode;
  document.getElementById("btnScaleP98").classList.toggle("active", mode === "p98");
  document.getElementById("btnScaleFull").classList.toggle("active", mode === "full");
  renderScatter();
}

function syncBoundInputs() {
  const m = METRICS[state.activeMetric];
  const crit = state.draftCriteria || {};
  const minRaw = crit[m.minKey];
  const maxRaw = crit[m.maxKey];

  const minInp = document.getElementById("minInput");
  const maxInp = document.getElementById("maxInput");
  const minSld = document.getElementById("minSlider");
  const maxSld = document.getElementById("maxSlider");

  minSld.min = m.sliderMin;
  minSld.max = m.sliderMax;
  minSld.step = m.step;
  maxSld.min = m.sliderMin;
  maxSld.max = m.sliderMax;
  maxSld.step = m.step;

  const minDisp = minRaw != null ? (minRaw / m.factor) : "";
  const maxDisp = maxRaw != null ? (maxRaw / m.factor) : "";
  if (document.activeElement !== minInp) minInp.value = minDisp === "" ? "" : Number(minDisp.toFixed(3));
  if (document.activeElement !== maxInp) maxInp.value = maxDisp === "" ? "" : Number(maxDisp.toFixed(3));
  minSld.value = minDisp === "" ? m.sliderMin : minDisp;
  maxSld.value = maxDisp === "" ? m.sliderMax : maxDisp;
  updatePreviewStat();
}

function onBoundInput(side) {
  if (!state.draftCriteria) state.draftCriteria = {};
  const m = METRICS[state.activeMetric];
  const inp = document.getElementById(side === "min" ? "minInput" : "maxInput");
  const sld = document.getElementById(side === "min" ? "minSlider" : "maxSlider");
  const key = side === "min" ? m.minKey : m.maxKey;
  if (inp.value === "" || inp.value == null) {
    state.draftCriteria[key] = null;
  } else {
    const val = parseFloat(inp.value);
    if (!Number.isNaN(val)) {
      state.draftCriteria[key] = val * m.factor;
      sld.value = val;
    }
  }
  state.criteriaDirty = true;
  updatePreviewStat();
  renderScatter();
}

function onBoundSlider(side) {
  if (!state.draftCriteria) state.draftCriteria = {};
  const m = METRICS[state.activeMetric];
  const inp = document.getElementById(side === "min" ? "minInput" : "maxInput");
  const sld = document.getElementById(side === "min" ? "minSlider" : "maxSlider");
  const key = side === "min" ? m.minKey : m.maxKey;
  const val = parseFloat(sld.value);
  inp.value = Number(val.toFixed(3));
  state.draftCriteria[key] = val * m.factor;
  state.criteriaDirty = true;
  updatePreviewStat();
  renderScatter();
}

function clearBound(side) {
  if (!state.draftCriteria) state.draftCriteria = {};
  const m = METRICS[state.activeMetric];
  const key = side === "min" ? m.minKey : m.maxKey;
  state.draftCriteria[key] = null;
  state.criteriaDirty = true;
  syncBoundInputs();
  renderScatter();
}

function resetDraftCutoffs() {
  const serverCrit = state.snap && state.snap.qc_distributions && state.snap.qc_distributions.criteria;
  state.draftCriteria = serverCrit ? Object.assign({}, serverCrit) : {};
  state.criteriaDirty = false;
  syncBoundInputs();
  renderScatter();
}

function updatePreviewStat() {
  const done = state.exposures.filter(e => e.status === "done");
  const kept = done.filter(e => evalDraftMovie(e, state.draftCriteria)).length;
  const pct = done.length ? ((100.0 * kept) / done.length).toFixed(0) : "100";
  const dirtyNote = state.criteriaDirty ? " (unsaved)" : "";
  document.getElementById("previewStat").innerHTML =
    "Preview: Keeps <b>" + kept + " / " + done.length + "</b> (" + pct + "%)" + dirtyNote;
}

async function applyCutoffs() {
  if (!state.draftCriteria) return;
  try {
    const res = await apiJson("/api/qc-thresholds", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.draftCriteria)
    });
    if (res.ok) {
      state.criteriaDirty = false;
      state.draftCriteria = Object.assign({}, res.qc_criteria);
      toast("Applied QC cutoffs: kept " + res.kept + " / " + res.total + " exposures");
      await refreshAll();
    } else {
      toast("Failed to apply cutoffs: " + (res.error || "error"));
    }
  } catch (err) {
    toast("Failed to apply cutoffs");
  }
}

function renderScatter() {
  const svg = document.getElementById("scatterSvg");
  const m = METRICS[state.activeMetric];
  const doneChrono = state.exposures
    .filter(e => e.status === "done")
    .slice()
    .reverse(); // oldest -> newest left-to-right

  const W = 680, H = 270;
  const padL = 48, padR = 14, padT = 22, padB = 26;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const pts = doneChrono
    .map((e, i) => ({ exp: e, idx: i, val: m.getter(e) }))
    .filter(p => p.val != null && Number.isFinite(p.val));

  if (!pts.length) {
    document.getElementById("outlierBadge").style.display = "none";
    svg.innerHTML =
      '<text x="' + (W / 2) + '" y="' + (H / 2) + '" text-anchor="middle" fill="#8da0bc" font-size="12">' +
      'No completed exposures with ' + esc(m.label) + ' data yet.</text>';
    return;
  }

  const crit = state.draftCriteria || {};
  const minCut = crit[m.minKey] != null ? crit[m.minKey] / m.factor : null;
  const maxCut = crit[m.maxKey] != null ? crit[m.maxKey] / m.factor : null;

  const vals = pts.map(p => p.val);
  const rawMax = Math.max(...vals);
  const p98 = percentile(vals, 98);
  let yMax;
  if (state.scaleMode === "p98") {
    const refCut = maxCut != null ? maxCut * 1.35 : 0;
    yMax = Math.max(p98 * 1.18, refCut, 1e-3);
    if (yMax > rawMax * 1.08) yMax = Math.max(rawMax * 1.08, refCut, 1e-3);
  } else {
    yMax = Math.max(rawMax * 1.08, maxCut != null ? maxCut * 1.15 : 0, 1e-3);
  }
  const yMin = 0;

  const xOf = i => padL + (pts.length === 1 ? plotW / 2 : (i / (pts.length - 1)) * plotW);
  const yOf = v => padT + plotH - ((Math.max(yMin, Math.min(yMax, v)) - yMin) / (yMax - yMin)) * plotH;

  let parts = [];

  // Grid lines & Y ticks
  const ticks = 4;
  for (let t = 0; t <= ticks; t++) {
    const tv = yMin + ((yMax - yMin) * t) / ticks;
    const ty = yOf(tv);
    parts.push('<line x1="' + padL + '" y1="' + ty.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + ty.toFixed(1) + '" stroke="#1f2c44" stroke-width="1"/>');
    const lbl = tv >= 100 ? Math.round(tv) : tv.toFixed(1);
    parts.push('<text x="' + (padL - 6) + '" y="' + (ty + 3.5).toFixed(1) + '" text-anchor="end" fill="#8da0bc" font-size="10" font-family="monospace">' + lbl + '</text>');
  }

  // Acceptance band
  const bandLow = minCut != null ? Math.max(yMin, minCut) : yMin;
  const bandHigh = maxCut != null ? Math.min(yMax, maxCut) : yMax;
  if (bandHigh > bandLow) {
    const yTop = yOf(bandHigh);
    const yBot = yOf(bandLow);
    parts.push('<rect x="' + padL + '" y="' + yTop.toFixed(1) + '" width="' + plotW + '" height="' + Math.max(1, yBot - yTop).toFixed(1) + '" fill="rgba(45, 212, 191, 0.08)"/>');
  }
  if (maxCut != null && maxCut <= yMax) {
    const ym = yOf(maxCut);
    parts.push('<line x1="' + padL + '" y1="' + ym.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + ym.toFixed(1) + '" stroke="#2dd4bf" stroke-width="1.3" stroke-dasharray="5 4"/>');
  }
  if (minCut != null && minCut >= yMin && minCut <= yMax) {
    const yn = yOf(minCut);
    parts.push('<line x1="' + padL + '" y1="' + yn.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + yn.toFixed(1) + '" stroke="#38bdf8" stroke-width="1.3" stroke-dasharray="5 4"/>');
  }

  // X axis label
  parts.push('<text x="' + (padL + plotW / 2) + '" y="' + (H - 5) + '" text-anchor="middle" fill="#8da0bc" font-size="10">Exposure index (oldest to newest, n=' + pts.length + ')</text>');

  // Points & top-rail outlier triangles
  let outliers = 0;
  pts.forEach((p, i) => {
    const x = xOf(i);
    const isOutlier = state.scaleMode === "p98" && p.val > yMax;
    const kept = evalDraftMovie(p.exp, crit);
    const isSel = p.exp.movie_id === state.selectedMovieId;
    const fill = kept ? "#2dd4bf" : "#f87171";
    const stroke = isSel ? "#ffffff" : (p.exp.qc_override === "keep" ? "#38bdf8" : (p.exp.qc_override === "reject" ? "#f59e0b" : "#090d14"));
    const sw = isSel ? 2.4 : (p.exp.qc_override ? 2.0 : 1.0);

    if (isOutlier) {
      outliers += 1;
      const ty = padT - 4;
      const tri = (x).toFixed(1) + "," + (ty - 5).toFixed(1) + " " + (x - 5.5).toFixed(1) + "," + (ty + 5).toFixed(1) + " " + (x + 5.5).toFixed(1) + "," + (ty + 5).toFixed(1);
      parts.push(
        '<polygon points="' + tri + '" fill="#f59e0b" stroke="' + stroke + '" stroke-width="' + sw + '" ' +
        'style="cursor:pointer;" data-mid="' + esc(p.exp.movie_id) + '" ' +
        'onmouseenter="showScatterTip(event, ' + i + ')" onmouseleave="hideScatterTip()" ' +
        'onclick="selectExposure(\'' + esc(p.exp.movie_id).replace(/'/g, "\\'") + '\', true)"/>'
      );
    } else {
      const y = yOf(p.val);
      if (isSel) {
        parts.push('<circle cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="8.5" fill="rgba(56, 189, 248, 0.28)"/>');
      }
      parts.push(
        '<circle cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="' + (isSel ? 5.2 : 4.2) + '" ' +
        'fill="' + fill + '" stroke="' + stroke + '" stroke-width="' + sw + '" style="cursor:pointer;" ' +
        'onmouseenter="showScatterTip(event, ' + i + ')" onmouseleave="hideScatterTip()" ' +
        'onclick="selectExposure(\'' + esc(p.exp.movie_id).replace(/'/g, "\\'") + '\', true)"/>'
      );
    }
  });

  window._scatterPts = pts;
  const ob = document.getElementById("outlierBadge");
  if (outliers > 0) {
    const capTxt = yMax >= 100 ? Math.round(yMax) : yMax.toFixed(1);
    ob.textContent = outliers + " outlier" + (outliers > 1 ? "s" : "") + " > " + capTxt + (m.unit ? " " + m.unit : "");
    ob.style.display = "inline-flex";
  } else {
    ob.style.display = "none";
  }

  svg.innerHTML = parts.join("");
}

function showScatterTip(evt, idx) {
  const pts = window._scatterPts || [];
  const p = pts[idx];
  if (!p) return;
  const m = METRICS[state.activeMetric];
  const e = p.exp;
  const tip = document.getElementById("scatterTooltip");
  const reasons = e.rejection_reasons || e.qc_reasons || [];
  const whyHtml = reasons.length
    ? '<div class="tt-why">Rejected: ' + esc(reasons.join("; ")) + '</div>'
    : '<div class="tt-ok">Passed all QC criteria</div>';
  const ovHtml = e.qc_override ? '<div style="color:var(--accent);">Override: ' + esc(e.qc_override) + '</div>' : '';
  tip.innerHTML =
    '<div class="tt-id num">' + esc(e.movie_id) + '</div>' +
    '<div class="tt-val num">' + esc(m.label) + ': ' + esc(m.fmt(p.val)) + '</div>' +
    whyHtml + ovHtml;

  const wrap = document.getElementById("scatterWrap").getBoundingClientRect();
  const lx = Math.min(wrap.width - 230, Math.max(8, evt.clientX - wrap.left + 12));
  const ly = Math.max(8, evt.clientY - wrap.top - 18);
  tip.style.left = lx + "px";
  tip.style.top = ly + "px";
  tip.style.display = "block";
}

function hideScatterTip() {
  document.getElementById("scatterTooltip").style.display = "none";
}

function selectExposure(movieId, disableAutoFollow) {
  if (disableAutoFollow) {
    state.autoFollow = false;
    updateAutoFollowBtn();
  }
  state.selectedMovieId = movieId;
  renderScatter();
  renderTable();
  renderInspectorMeta();
  loadInspectorMedia();
}

function toggleAutoFollow() {
  state.autoFollow = !state.autoFollow;
  updateAutoFollowBtn();
  if (state.autoFollow) {
    const done = state.exposures.filter(e => e.status === "done");
    if (done.length) selectExposure(done[0].movie_id, false);
  }
}

function updateAutoFollowBtn() {
  const btn = document.getElementById("btnAutoFollow");
  btn.textContent = "Auto-follow: " + (state.autoFollow ? "ON" : "OFF");
  btn.classList.toggle("active", state.autoFollow);
}

function stepExposure(delta) {
  const done = state.exposures.filter(e => e.status === "done");
  if (!done.length) return;
  const idx = done.findIndex(e => e.movie_id === state.selectedMovieId);
  const nextIdx = idx < 0 ? 0 : Math.max(0, Math.min(done.length - 1, idx + delta));
  selectExposure(done[nextIdx].movie_id, true);
}

function getSelectedExposure() {
  return state.exposures.find(e => e.movie_id === state.selectedMovieId) || null;
}

function renderInspectorMeta() {
  const e = getSelectedExposure();
  if (!e) return;
  document.getElementById("inspTitle").textContent = "Inspector: " + e.movie_id;
  document.getElementById("imCtf").textContent = e.ctf_max_res_a != null ? e.ctf_max_res_a.toFixed(2) + " A" : "-";
  const defUm = (e.defocus_u_a != null && e.defocus_v_a != null) ? (0.5 * (e.defocus_u_a + e.defocus_v_a) / 10000.0).toFixed(2) + " um" : "-";
  document.getElementById("imDef").textContent = defUm;
  document.getElementById("imMot").textContent = e.total_motion_a != null ? e.total_motion_a.toFixed(1) + " A" : "-";
  document.getElementById("imIce").textContent = e.ice_score != null ? e.ice_score.toFixed(2) : "-";
  document.getElementById("imAst").textContent = e.astigmatism_a != null ? Math.round(e.astigmatism_a) + " A" : "-";
  document.getElementById("imPart").textContent = String(e.num_particles || 0);

  document.getElementById("viewDenoised").disabled = !e.has_denoised;
  if (state.viewMode === "denoised" && !e.has_denoised) {
    state.viewMode = "raw";
    updateViewButtons();
  }

  const reasons = e.rejection_reasons || e.qc_reasons || [];
  const chips = [];
  if (e.qc_override === "keep") chips.push('<span class="chip-tag override">Force Kept</span>');
  if (e.qc_override === "reject") chips.push('<span class="chip-tag warn">Force Rejected</span>');
  if (e.qc_pass && !reasons.length) {
    chips.push('<span class="chip-tag pass">QC Passed</span>');
  } else {
    reasons.forEach(r => chips.push('<span class="chip-tag fail">' + esc(r) + '</span>'));
  }
  document.getElementById("inspReasons").innerHTML = chips.join("");

  document.getElementById("inspStatusText").textContent =
    (e.qc_pass ? "KEPT" : "REJECTED") + (e.qc_override ? " (manual " + e.qc_override + ")" : " (auto)");
  document.getElementById("btnForceKeep").classList.toggle("active", e.qc_override === "keep");
  document.getElementById("btnForceReject").classList.toggle("active", e.qc_override === "reject");
  document.getElementById("btnForceAuto").classList.toggle("active", !e.qc_override);
}

async function loadInspectorMedia() {
  const e = getSelectedExposure();
  const img = document.getElementById("inspImg");
  const empty = document.getElementById("inspEmpty");
  const scaleBar = document.getElementById("scaleBar");

  if (!e || !e.has_raw) {
    img.style.display = "none";
    empty.style.display = "block";
    scaleBar.style.display = "none";
    document.getElementById("picksSvg").style.display = "none";
    return;
  }

  const encId = encodeURIComponent(e.movie_id);
  const mode = (state.viewMode === "denoised" && !e.has_denoised) ? "raw" : state.viewMode;
  img.src = "/api/exposures/" + encId + "/image?mode=" + encodeURIComponent(mode);
  img.style.display = "block";
  empty.style.display = "none";

  const px = (state.snap && state.snap.session && state.snap.session.pixel_size) || 1.0;
  scaleBar.textContent = mode === "fft" ? "2D FFT Power Spectrum" : ("Pixel size: " + px + " A/px | " + mode.toUpperCase());
  scaleBar.style.display = "block";

  if (state.currentPicks.movie_id !== e.movie_id) {
    try {
      state.currentPicks = await apiJson("/api/exposures/" + encId + "/picks");
    } catch (err) {
      state.currentPicks = { movie_id: e.movie_id, width: 0, height: 0, picks: [] };
    }
  }
  document.getElementById("btnPicks").textContent = "Picks (" + (state.currentPicks.picks || []).length + ")";
  syncPicksOverlay();
}

function syncPicksOverlay() {
  const svg = document.getElementById("picksSvg");
  const img = document.getElementById("inspImg");
  const picks = (state.currentPicks && state.currentPicks.picks) || [];
  if (!state.showPicks || state.viewMode === "fft" || !picks.length || img.style.display === "none") {
    svg.style.display = "none";
    return;
  }
  const imgRect = img.getBoundingClientRect();
  const boxRect = document.getElementById("inspBox").getBoundingClientRect();
  if (imgRect.width <= 0 || imgRect.height <= 0) return;

  svg.style.left = ((imgRect.left - boxRect.left) / state.zoom) + "px";
  svg.style.top = ((imgRect.top - boxRect.top) / state.zoom) + "px";
  svg.style.width = (imgRect.width / state.zoom) + "px";
  svg.style.height = (imgRect.height / state.zoom) + "px";
  svg.style.display = "block";

  const r = Math.max(10, Math.min(24, 18 / Math.sqrt(state.zoom)));
  svg.innerHTML = picks.map(p => {
    const cx = (p[0] * 1000).toFixed(1);
    const cy = (p[1] * 1000).toFixed(1);
    return '<circle cx="' + cx + '" cy="' + cy + '" r="' + r.toFixed(1) + '" fill="none" stroke="#2dd4bf" stroke-width="3.2" stroke-opacity="0.88"/>';
  }).join("");
}

function updateViewButtons() {
  document.getElementById("viewRaw").classList.toggle("active", state.viewMode === "raw");
  document.getElementById("viewDenoised").classList.toggle("active", state.viewMode === "denoised");
  document.getElementById("viewFft").classList.toggle("active", state.viewMode === "fft");
}

function setViewMode(mode) {
  const e = getSelectedExposure();
  if (mode === "denoised" && e && !e.has_denoised) {
    toast("No denoised micrograph available for this exposure");
    return;
  }
  state.viewMode = mode;
  updateViewButtons();
  loadInspectorMedia();
}

function togglePicks() {
  state.showPicks = !state.showPicks;
  document.getElementById("btnPicks").classList.toggle("active", state.showPicks);
  syncPicksOverlay();
}

function setZoom(val) {
  state.zoom = parseFloat(val) || 1;
  document.getElementById("inspBox").style.transform = "scale(" + state.zoom + ")";
  syncPicksOverlay();
}

function setContrast(mode) {
  state.contrast = mode;
  const img = document.getElementById("inspImg");
  img.classList.remove("contrast-high", "contrast-invert");
  if (mode === "high") img.classList.add("contrast-high");
  if (mode === "invert") img.classList.add("contrast-invert");
}

async function setOverride(override) {
  const e = getSelectedExposure();
  if (!e) return;
  try {
    const res = await apiJson("/api/exposures/" + encodeURIComponent(e.movie_id) + "/override", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ override })
    });
    if (res.ok) {
      toast("Set " + e.movie_id + " -> " + override);
      await refreshAll();
    }
  } catch (err) {
    toast("Override failed");
  }
}

/* ZONE 4: 2D Class Gallery */
function setClassSort(mode) {
  state.classSort = mode;
  document.getElementById("sortScore").classList.toggle("active", mode === "score");
  document.getElementById("sortParticles").classList.toggle("active", mode === "particles");
  document.getElementById("sortResolution").classList.toggle("active", mode === "resolution");
  renderGallery();
}

function onClassScoreInput(val) {
  document.getElementById("classScoreVal").textContent = Number(val).toFixed(2);
}

async function applyClassScore(val) {
  const score = parseFloat(val);
  document.getElementById("classScoreVal").textContent = score.toFixed(2);
  try {
    const res = await apiJson("/api/classes/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ min_score: score })
    });
    if (res.ok && res.gallery) {
      state.gallery = res.gallery;
      renderGallery();
      toast("Updated 2D selection (min score " + score.toFixed(2) + ")");
      await refreshAll();
    }
  } catch (err) {}
}

async function toggleClassTile(classId) {
  if (!state.gallery || !state.gallery.classes) return;
  const currentIds = new Set(state.gallery.classes.filter(c => c.selected).map(c => c.class_id));
  if (currentIds.has(classId)) currentIds.delete(classId);
  else currentIds.add(classId);
  try {
    const res = await apiJson("/api/classes/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ selected_ids: Array.from(currentIds) })
    });
    if (res.ok && res.gallery) {
      state.gallery = res.gallery;
      renderGallery();
      await refreshAll();
    }
  } catch (err) {}
}

function renderGallery() {
  const g = state.gallery;
  const grid = document.getElementById("galleryGrid");
  const sum = document.getElementById("gallerySummary");
  if (!g || !g.classes || !g.classes.length) {
    sum.textContent = "Waiting for first Class2D round";
    grid.innerHTML = '<div style="color:var(--muted);font-size:12px;">2D class averages appear automatically once enough QC-passing particles are picked.</div>';
    return;
  }

  sum.textContent =
    "Round " + g.round_num + ": " + g.num_selected_classes + "/" + g.num_classes +
    " selected (" + (g.num_selected_particles || 0).toLocaleString() + " particles, mean " +
    (g.mean_selected_score || 0).toFixed(2) + ")";

  const items = g.classes.slice();
  if (state.classSort === "particles") {
    items.sort((a, b) => (b.particle_count || 0) - (a.particle_count || 0));
  } else if (state.classSort === "resolution") {
    items.sort((a, b) => (a.resolution_a || 99) - (b.resolution_a || 99));
  } else {
    items.sort((a, b) => (b.score || 0) - (a.score || 0));
  }

  grid.innerHTML = items.map(c => {
    const scColor = c.score >= 0.5 ? "var(--pass)" : "var(--muted)";
    return (
      '<div class="cls-tile ' + (c.selected ? "selected" : "") + '" onclick="toggleClassTile(' + c.class_id + ')" title="Click to toggle selection for STAR export">' +
      (c.image_data_url ? '<img src="' + c.image_data_url + '" alt="Class ' + c.class_id + '">' : '') +
      '<div class="cls-score num"><span>#' + c.class_id + '</span><span style="color:' + scColor + '">' + Number(c.score || 0).toFixed(2) + '</span></div>' +
      '<div class="cls-meta num">' + (c.particle_count || 0) + ' ptcl | ' + Number(c.resolution_a || 0).toFixed(1) + ' A</div>' +
      '</div>'
    );
  }).join("");
}

/* ZONE 5: Recent Exposures Table & Event Log */
function setTableFilter(flt) {
  state.tableFilter = flt;
  ["all", "kept", "rejected", "failed"].forEach(k => {
    const id = "flt" + k.charAt(0).toUpperCase() + k.slice(1);
    document.getElementById(id).classList.toggle("active", k === flt);
  });
  renderTable();
}

function renderTable() {
  const tbody = document.getElementById("expTableBody");
  const q = (document.getElementById("searchBox").value || "").trim().toLowerCase();
  const rows = state.exposures.filter(e => {
    if (state.tableFilter === "kept" && !(e.status === "done" && e.qc_pass)) return false;
    if (state.tableFilter === "rejected" && !(e.status === "done" && !e.qc_pass)) return false;
    if (state.tableFilter === "failed" && e.status !== "failed") return false;
    if (q && !String(e.movie_id || "").toLowerCase().includes(q)) return false;
    return true;
  });

  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="8" style="color:var(--muted);padding:10px;">No exposures match current filter.</td></tr>';
    return;
  }

  tbody.innerHTML = rows.slice(0, 150).map(e => {
    const isSel = e.movie_id === state.selectedMovieId;
    let statusChip;
    if (e.status === "failed") {
      statusChip = '<span class="chip-tag fail">Failed</span>';
    } else if (e.status !== "done") {
      statusChip = '<span class="chip-tag warn">' + esc(e.status) + '</span>';
    } else if (e.qc_pass) {
      statusChip = '<span class="chip-tag pass">' + (e.qc_override === "keep" ? "Kept (manual)" : "Kept") + '</span>';
    } else {
      statusChip = '<span class="chip-tag fail">' + (e.qc_override === "reject" ? "Rej (manual)" : "Rejected") + '</span>';
    }

    const defUm = (e.defocus_u_a != null && e.defocus_v_a != null) ? (0.5 * (e.defocus_u_a + e.defocus_v_a) / 10000.0).toFixed(2) + " um" : "-";
    const reasons = e.status === "failed"
      ? (e.error ? '<span class="chip-tag fail">' + esc(e.error) + '</span>' : '<span class="chip-tag fail">Stage error</span>')
      : ((e.rejection_reasons || e.qc_reasons || []).map(r => '<span class="chip-tag fail">' + esc(r) + '</span>').join(" ") || '<span style="color:var(--muted);">-</span>');

    return (
      '<tr class="' + (isSel ? "row-selected" : "") + '" onclick="selectExposure(\'' + esc(e.movie_id).replace(/'/g, "\\'") + '\', true)">' +
      '<td class="num">' + esc(e.movie_id) + '</td>' +
      '<td>' + statusChip + '</td>' +
      '<td class="num">' + (e.ctf_max_res_a != null ? e.ctf_max_res_a.toFixed(2) + " A" : "-") + '</td>' +
      '<td class="num">' + defUm + '</td>' +
      '<td class="num">' + (e.total_motion_a != null ? e.total_motion_a.toFixed(1) + " A" : "-") + '</td>' +
      '<td class="num">' + (e.ice_score != null ? e.ice_score.toFixed(2) : "-") + '</td>' +
      '<td class="num">' + (e.num_particles || 0) + '</td>' +
      '<td>' + reasons + '</td>' +
      '</tr>'
    );
  }).join("");
}

function renderEvents() {
  const events = (state.snap && state.snap.events) || [];
  document.getElementById("eventCount").textContent = String(events.length);
  document.getElementById("eventsList").innerHTML = events.slice().reverse().map(ev => {
    const dt = new Date((ev.ts || 0) * 1000).toLocaleTimeString();
    return '<div class="ev-row ' + esc(ev.level || "info") + '">[' + esc(dt) + '] [' + esc(ev.stage) + '] ' + esc(ev.message) + '</div>';
  }).join("");
}

/* Global Controls */
async function togglePause() {
  const paused = !!(state.snap && state.snap.session && state.snap.session.paused);
  await apiJson("/api/control", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action: paused ? "resume" : "pause" })
  });
  toast(paused ? "Streaming resumed" : "Streaming paused");
  await refreshAll();
}

async function toggleSmallParticle() {
  const cur = !!(state.snap && state.snap.session && state.snap.session.small_particle);
  await apiJson("/api/control", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action: "set_small_particle", enabled: !cur })
  });
  toast(!cur ? "<100 kDa denoise preset enabled" : "<100 kDa denoise preset disabled");
  await refreshAll();
}

async function triggerClass2D() {
  await apiJson("/api/control", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action: "trigger_class2d" })
  });
  toast("Class2D round requested");
}

async function exportStar() {
  const res = await apiJson("/api/export-star", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({})
  });
  toast("Exported " + (res.num_micrographs || 0) + " mics, " + (res.num_particles || 0) + " particles to " + (res.export_dir || "exports"));
}

/* Keyboard Shortcuts (2 AM rapid screening) */
document.addEventListener("keydown", ev => {
  const tag = (ev.target && ev.target.tagName || "").toLowerCase();
  if (tag === "input" || tag === "textarea" || tag === "select") return;
  if (ev.key === "j") { ev.preventDefault(); stepExposure(1); }
  else if (ev.key === "k") { ev.preventDefault(); stepExposure(-1); }
  else if (ev.key === "d") { ev.preventDefault(); setViewMode(state.viewMode === "denoised" ? "raw" : "denoised"); }
  else if (ev.key === "p") { ev.preventDefault(); togglePicks(); }
  else if (ev.key === "f") { ev.preventDefault(); setViewMode(state.viewMode === "fft" ? "raw" : "fft"); }
  else if (ev.key === "x") {
    ev.preventDefault();
    const e = getSelectedExposure();
    if (!e) return;
    const nextOv = e.qc_override === "reject" ? "keep" : (e.qc_override === "keep" ? "auto" : "reject");
    setOverride(nextOv);
  } else if (ev.key === " ") {
    ev.preventDefault();
    toggleAutoFollow();
  }
});

window.addEventListener("resize", () => syncPicksOverlay());

// Initial load + lightweight polling (plus SSE hook when live)
refreshAll();
setInterval(refreshAll, 2500);
</script>
</body>
</html>
"""
