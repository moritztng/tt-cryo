```text
████████╗████████╗         ██████╗██████╗ ██╗   ██╗ ██████╗
╚══██╔══╝╚══██╔══╝        ██╔════╝██╔══██╗╚██╗ ██╔╝██╔═══██╗
   ██║      ██║    █████╗ ██║     ██████╔╝ ╚████╔╝ ██║   ██║
   ██║      ██║    ╚════╝ ██║     ██╔══██╗  ╚██╔╝  ██║   ██║
   ██║      ██║           ╚██████╗██║  ██║   ██║   ╚██████╔╝
   ╚═╝      ╚═╝            ╚═════╝╚═╝  ╚═╝   ╚═╝    ╚═════╝
```

Open-source cryo-EM single-particle analysis on Tenstorrent hardware, for structural biology and drug discovery
teams. Built on RELION, TT-Cryo covers the full pipeline from raw movies to refined 3D maps, runs on QuietBox 2
workstations and Galaxy servers, and is free for commercial use.

A QuietBox 2 ($10k) delivers 2.8x to 12.8x more throughput per dollar than an RTX PRO 6000 Blackwell workstation
(~$17.5k) across motion correction, denoising, picking, class ranking, Blush and 3D refinement. Full tables,
pricing and raw results: [docs/benchmarks.md](docs/benchmarks.md).

## Quick start

```bash
# Install and check your host (reads sysfs only, never opens a card)
git clone https://github.com/moritztng/tt-cryo.git && cd tt-cryo
pip install -e . && tt-cryo doctor

# Build patched RELION 5 (--preset galaxy on a 32-chip Galaxy, cpu-fixes without Tenstorrent hardware)
tt-cryo build-relion --preset standard --out ./relion-build

# Preview the full pipeline, then drop --dry-run to run it
tt-cryo run --i movies.star --o spa_run/ --preset workstation --particle-diameter 200 --movies-dir Movies/ --blush --dry-run
```

Setup details for workstations and Galaxy are in [docs/quickstart.md](docs/quickstart.md).

## Pipeline

Every stage reads and writes standard RELION STAR and MRC2014 files, so you can run it alone or mix it with RELION.
Native Falcon 4 `.eer` and TIFF movies are supported, and no stage depends on academic-only tools such as crYOLO
or MotionCor2.

- **Motion correction** (`tt-cryo motioncorr`): MotionCor3-compatible patch alignment and dose weighting.
- **Preprocessing** (`tt-cryo preprocess`): CTFFIND5/4 and particle extraction.
- **Denoising, picking, class ranking** (`denoise`, `pick`, `rank`): Topaz-Denoise, Topaz and ClassRanker. [docs](docs/picking-denoising.md)
- **2D/3D classification, ab-initio, 3D refinement** (`classify2d`, `init-model`, `classify3d`, `refine`): RELION 5 with its compute on Tenstorrent. [docs](docs/relion-engine.md)
- **Blush regularization** (`tt-cryo blush`, or `refine --blush`): helps small particles. [docs](docs/blush.md)
- **CTF refinement and Bayesian polishing** (`ctf-refine`, `polish`). [docs](docs/polish-ctf.md)
- **Live microscope-side processing** (`tt-cryo live`): streaming with a local web QC dashboard. [docs](docs/live-streaming.md)
- **Whole pipeline** (`tt-cryo run`): one command with `--stages` and `--resume`.

Package layout and license boundaries: [docs/architecture.md](docs/architecture.md).

## Using with AI agents

`tt-cryo` is built for both scientists and AI agents. Every command supports `--json` (uniform
envelope on success and error paths), `--dry-run` on every command that writes or runs something, deterministic exit codes (`0`, `2`, `3`, `4`, `5`, `6`),
structured `qc_verdict` and `next_actions`, and idempotent receipt-based `run --resume`.

```bash
tt-cryo schema --json        # discover all commands, flags, I/O contracts, and exit codes
tt-cryo doctor --json        # host + Blackhole AICLK preflight without opening a card
tt-cryo info --json          # version, presets, pipeline stages and headline benchmarks
```

Read [`AGENTS.md`](AGENTS.md) for the full CLI and live HTTP API contract (`/api/qc-verdict`,
`/api/classes?include_images=0`), or install [`skills/tt-cryo/SKILL.md`](skills/tt-cryo/SKILL.md).

<details>
<summary>Standalone RELION 5 CPU speed patches, tests, and migration from <code>tt-relion</code></summary>

### Standalone RELION 5 CPU speed fixes (no Tenstorrent hardware required)

Build with `tt-cryo build-relion --preset cpu-fixes --out ./relion-cpu-build` to apply three
verified patches from [`integrations/relion/`](integrations/relion/) on any CPU or GPU host:

- `relion5-coarse-blocking.patch`: fixes a modulo bug in `src/acc/acc_helper_functions_impl.h` (2.99x faster coarse pass, bit-identical output).
- `relion5-nonzeroprob.patch`: caches per-sampling constants in `HealpixSampling::selectOrientationsWithNonZeroPriorProbability` (54x faster for that call).
- `relion5-mpi-block.patch`: caps MPI P2P blocks at 1 GiB so box-360 `--pad 2` jobs (>4 GiB) do not truncate half 2.

### Running the tests

```bash
pip install -e '.[torch,dev]'
pytest tests/                                                        # host only, never opens a card
TT_RUN_DEVICE_TESTS=1 pytest tests/test_blush.py                     # live Blackhole Blush parity
TT_CRYO_DEVICE_TESTS=1 pytest tests/test_pick_denoise_rank.py  # live pick/denoise/rank parity
pytest tests/test_fft2d.py --chip 0                                  # live Blackhole 2D FFT parity
```

### Migration from `tt-relion`

`moritztng/tt-relion` was renamed to `moritztng/tt-cryo`. The `tt_relion` compatibility
package and `tt-relion` console alias remain available so existing scripts keep working.

</details>

## Acknowledgements

Thanks to Eugene Valkov at the National Cancer Institute (NCI) for early testing, feedback, and helping catch
real-world issues (affiliation listed for identification only; no NIH or NCI endorsement is implied).

TT-Cryo builds on RELION, Blush and ClassRanker (Scheres lab, MRC LMB), Topaz and Topaz-Denoise (Tristan Bepler,
Berger lab, MIT, and Alex Noble, NYSBC), MotionCor (Agard and Cheng labs, UCSF, and CZ Imaging Institute), CTFFIND
(Grigorieff lab, UMass Chan) and EMPIAR (EMBL-EBI) datasets. Thank you.

## Citing

If TT-Cryo helps your work, please cite the methods behind the stages you ran. The papers and DOIs are in
[docs/citing.md](docs/citing.md).

## License

- `tt_cryo/` and `tt_relion/` (core package, CLI, `io/`, `preprocess/`, `pipeline/`, `pick/`, `polish/`, `refine/`, `primitives/*.py`, and original device kernels under `pick/kernels/`, `preprocess/kernels/`, `polish/kernels/`, `refine/kernels/`): **MIT** (`LICENSE`)
- `tt_cryo/primitives/kernels/fft2d/`: **Apache-2.0** (Tenstorrent Metalium-derived 2D FFT kernels; `LICENSE` and `NOTICE` in that directory)
- `integrations/relion/`: **GPL-2.0** (RELION 5 patches and `src_acc_tt/` bridge, isolated under `integrations/relion/LICENSE`)
- Upstream weights, downloaded on demand with SHA-256 verification: Topaz and Topaz-Denoise **GPL-3.0**, ClassRanker and Blush **CC BY 4.0**
