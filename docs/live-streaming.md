# Microscope-Side Live Streaming (`tt-microscopy live`)

`tt-microscopy live` runs on-the-fly cryo-EM preprocessing, picking, 2D classification, and class ranking directly on a Tenstorrent QuietBox 2 (4x Blackhole) beside a Titan Krios or Talos Arctica.

## Workflow

As EPU or SerialEM writes movies (`.eer`, `.tif`, `.tiff`, `.mrc`, `.mrcs`) to the watched directory:

1. **Stable-file detection**: waits until each file's size and mtime stop changing (`--stable-seconds`) so partial transfers are never read mid-copy.
2. **MotionCorr**: aligns movie frames and records drift trajectories and total/early/late motion.
3. **CTF estimation and QC**: runs CTFFIND5 (or built-in power-spectrum estimation) to measure defocus, astigmatism, CTF fit resolution, and ice score, then filters out micrographs failing QC thresholds.
4. **Cold Pick (Round 1)**: optionally denoises micrographs with Topaz-Denoise (`--small-particle` enables this automatically for noisy `<100 kDa` targets) and picks particles with Topaz `resnet8_u64`.
5. **Streaming Class2D and ClassRanker**: once enough QC-passing particles accumulate (`--class2d-min-particles`), runs streaming 2D classification and scores classes with RELION `ClassRanker v1.0`.
6. **Iterative Improvement (Round 2+)**: feeds selected high-scoring 2D classes and calibrated thresholds back into picking for subsequent movies, then refreshes 2D classes continuously as new data arrives.

All state persists to `live_state.sqlite3` and `live_state.json` inside `--out`. Stopping or crashing never reprocesses finished micrographs.

## Quick start on QuietBox 2

```bash
# Standard 300 kV Titan Krios session on 4 Blackhole chips
tt-microscopy live \
  --watch /data/krios/session_01/Images-Disc1 \
  --out /data/live/session_01 \
  --pixel-size 0.83 \
  --voltage 300 \
  --cs 2.7 \
  --dose 45.0 \
  --devices 0,1,2,3 \
  --port 8765
```

For small (`<100 kDa`) noisy drug-discovery targets, add `--small-particle` to turn on Topaz-Denoise automatically and tighten particle diameter and CTF QC cutoffs:

```bash
tt-microscopy live \
  --watch /data/arctica/kinase_01 \
  --out /data/live/kinase_01 \
  --pixel-size 0.85 \
  --voltage 200 \
  --dose 50.0 \
  --small-particle \
  --devices 0,1,2,3
```

Open `http://127.0.0.1:8765` in a browser (or forward port `8765` over SSH) to monitor the session live.

## QuietBox 2 4-chip lane partition

`--devices` controls how Blackhole chips are assigned across streaming lanes:

| `--devices` | Mode | Chip 0 | Chip 1 | Chips 2-3 |
|---|---|---|---|---|
| `0,1,2,3` (default) | `quietbox-4chip` | MotionCorr | Topaz-Denoise, Topaz Pick, ClassRanker | Streaming Class2D |
| `0,1` | `dual-chip` | MotionCorr + Neural (time-sliced) | Streaming Class2D | - |
| `0` | `single-chip` | All accelerator stages (time-sliced) | - | - |
| `cpu` | `cpu-only` | Host CPU fallback | - | - |

Preview the lane plan before starting with `--dry-run` (or `--dry-run --json`).

## Live web QC dashboard

The dashboard uses a 5-zone dark-room layout served locally via Python's standard library (`http.server`) with zero Node/npm build steps and zero external CDN requests, so it works on isolated microscope networks.

It provides:
- **Session status and verdict bar**: live `qc_verdict`, rolling `movies/hr`, `particles/hr`, QC pass rate, active picking round, and per-stage queue depths.
- **Interactive exposure inspector**: click any micrograph to inspect the aligned image, pick overlays, CTF fit, and drift trajectory, or override accept/reject decisions (`a` / `x` shortcuts).
- **Live QC threshold filters**: adjust defocus, CTF resolution, astigmatism, motion, and ice cutoffs interactively and see pass/fail counts update immediately.
- **2D class curation gallery**: rendered PNG class averages sorted by `ClassRanker v1.0` score with particle counts, estimated resolution, and click-to-toggle selection.
- **Hardware lane panel and controls**: per-chip lane assignment, utilization, temperature, live `AICLK` (flagged if below 1300 MHz), Pause/Resume, `<100 kDa` Denoise toggle, Run Class2D Now, and Export RELION STAR.

## CLI controls and STAR export

Control a running session or inspect an offline output directory from any terminal:

```bash
# Inspect live throughput, QC pass rate, and hardware state
tt-microscopy live status --port 8765 --json

# Pause or resume ingestion without losing state
tt-microscopy live pause --port 8765
tt-microscopy live resume --port 8765

# Export RELION-5 STAR files on demand (micrographs_ctf.star, particles.star, selected_classes.star)
tt-microscopy live export-star --port 8765
```

Exported files are written to `<out>/exports/`:
- `micrographs_ctf.star`: QC-passing aligned micrographs with optics group, CTF parameters, and accumulated motion.
- `particles.star`: picked coordinates merged with micrograph optics and CTF metadata.
- `selected_classes.star`: `ClassRanker`-selected 2D classes from the latest completed round.

### HTTP API for scripts and AI agents

Running sessions expose JSON endpoints on `http://127.0.0.1:<port>`:
- `GET /api/qc-verdict`: single machine-readable health verdict (`qc_verdict`, `next_actions`, `stats`).
- `GET /api/status`, `/api/movies`, `/api/exposures`: session snapshot, throughput, queues, and per-micrograph QC metrics (plus `/api/exposures/<id>/image` and `/picks`).
- `GET /api/classes?include_images=0`: latest 2D class scores without base64 PNG thumbnails.
- `POST /api/qc-thresholds`, `/api/exposures/<id>/override`, `/api/classes/select`: update live QC cutoffs, override micrograph accept/reject, or toggle 2D class selections.
- `POST /api/control` and `POST /api/export-star`: pause, resume, trigger Class2D, toggle `<100 kDa` mode, or export STAR files.

## Key CLI options

| Flag | Default | Description |
|---|---|---|
| `--watch` | required | Incoming movie directory (watched recursively) |
| `--out` | required | Output directory for state DB, aligned micrographs, picks, 2D classes, and exports |
| `--pixel-size` | `1.0` | Detector pixel size in Angstroms |
| `--voltage` | `300.0` | Accelerating voltage in kV |
| `--cs` | `2.7` | Spherical aberration in mm |
| `--dose` | `40.0` | Total electron dose in e-/A^2 |
| `--devices` | `0,1,2,3` | Blackhole chip indices (`cpu` for host-only) |
| `--port` | `8765` | Local HTTP port for the QC dashboard |
| `--small-particle` | off | Enable `<100 kDa` denoise-assisted preset |
| `--class2d-min-particles` | `500` | QC-passing particles required before Round 1 Class2D |
| `--class2d-interval-particles` | `500` | New particles between subsequent Class2D rounds |
| `--rank-threshold` | `0.5` | Minimum `ClassRanker` score for class selection |
| `--stable-seconds` | `2.0` | Seconds a file size must stay constant before queuing |
| `--backend` | `auto` | Neural backend (`auto`, `ttnn`, `torch`, `cpu`) |
| `--dry-run` / `--json` | off | Print lane plan or emit structured JSON |

## Verified throughput on QuietBox 2

Measured end-to-end on real RELION-5.0 tutorial micrographs (`3838x3710`, 1x Blackhole p300c neural chip at `1312-1350 MHz`, median `1350 MHz`):

| Mode | Warm time / micrograph | Sustainable neural-lane throughput |
|---|---|---|
| Topaz `resnet8_u64` pick (`scale=4`) | `0.28 s` | `~12,900 micrographs/hr` |
| `<100 kDa` preset (`unet-small` denoise + Topaz pick) | `4.16-5.28 s` | `680-865 micrographs/hr` |
| Streaming Class2D + `ClassRanker v1.0` (`2,219` particles, `K=12`) | `0.36-0.40 s / round` | non-blocking background lane |

