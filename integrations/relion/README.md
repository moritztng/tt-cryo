# RELION 5 on Tenstorrent

This directory holds everything needed to make RELION 5 call Tenstorrent kernels for its expectation step.
It is a fork overlay, not a vendored copy: `relion5-tt.patch` applies to a clean `3dem/relion` `ver5.0`
checkout and `src_acc_tt/` drops into `src/acc/tt/`.

Nothing here is merged into RELION upstream and nothing here is enabled by default.

## What it does

RELION's accelerator seam, `src/acc`, already carries four backends (`cuda`, `hip`, `sycl`, `cpu`).
The patch adds a fifth entry point at the layer where RELION passes whole tensors rather than launch
geometry: `runDiff2KernelCoarse` in `src/acc/acc_helper_functions_impl.h`. When the shape is a 3D
reference against 2D data, the call is handed to `TTBridge::diff2Coarse` and RELION's own kernel is
skipped. Every other shape, and any failure, falls through to the existing code, so a broken device
degrades to CPU instead of failing the refinement.

`src/acc/tt/tt_bridge.cpp` is the only file in RELION that knows about Python. It embeds one CPython
interpreter per process and imports `tt_cryo.refine.relion` (falling back to the `tt_relion.relion`
compatibility shim), passing RELION's own buffers as memoryviews so nothing is copied. The interface is
plain C++ over plain arrays, so replacing the embedded interpreter with a C++ libttnn implementation later
needs no change anywhere else in RELION.

## Build

```sh
git clone --branch ver5.0 --depth 1 https://github.com/3dem/relion
cd relion && git apply /path/to/relion5-tt.patch
mkdir -p src/acc/tt && cp /path/to/src_acc_tt/* src/acc/tt/
mkdir build && cd build
cmake .. -DALTCPU=ON -DTT=ON -DCUDA=OFF -DGUI=OFF -DMKLFFT=OFF -DFETCH_WEIGHTS=OFF
make -j
```

`relion5-tt-candidates.patch` (optional, apply after `relion5-tt.patch`) hands the coarse pass over in
candidate form: RELION passes the log priors of its orientations and translations with the particle, and
gets back only the samples whose `diff2 - log(pdf_orientation) - log(pdf_offset)` lies within
`TT_RELION_CAND_WINDOW` of the particle's best (40 is the tested value; unset or 0 keeps the dense block).
RELION's own significance rule (exponent, sort, cumulative sum, `adaptive_fraction` threshold) then runs
on that list instead of on the dense orientation x translation block, and the fine projection setup and
job builder read the sparse significant indices directly without allocating or scanning the dense coarse
weight and significance arrays. It applies to a single-image
particle with a fine pass to follow (`--oversampling` above 0) and no first-iteration cross-correlation;
every other case, and any call the bridge declines, takes the dense path unchanged.
On the global finer iteration of the dev cell (four chips, 13 digits) a window of 40 gave the poses of the
CPU arm, 0 of 13,156 differ and every particle has the same number of significant samples, with the E-step
at 2.07 min against 2.55 min dense (`results/e2e_cand`). On a local-search iteration the window and the dense
block differ from the CPU arm in the same single pose of 13,156, and the E-step takes 2.67 min against 3.38 min
(`results/e2e_it024`).

`relion5-particle-arena.patch` (optional) lets `--j` exceed the number of cores. RELION's `--cpu` path
runs its particle loop in TBB's default arena, which stops at the core count whatever `--j` says. With
the expectation step on a card a particle thread mostly waits for its batch, and the number of waiting
threads is what fills a batch, so the patch gives the loop an arena of `--j` slots.

`TT=ON` requires `ALTCPU=ON`: the kernels that are not offloaded yet compile from `src/acc/cpu`, and
`ALTCPU` is also what defines `PROJECTOR_NO_TEXTURES`, which makes the padded Fourier reference a plain
array instead of a texture object. `TT=ON` without `ALTCPU=ON` is a configure-time error.

Needs Python development headers (`python3-dev`).

### Host-speed patches: the measured Galaxy build

Many `relion5-*.patch` files after `relion5-tt.patch` make RELION's own host work faster (back-projection,
reconstruction, FFT windowing, image reads, MRC writes, MPI sums) so that the host keeps up with 32 chips.
The binary behind the latest 32-chip Galaxy Refine3D number in `results/relion_galaxy_32chip.json` (run140,
675.80 s, all FSC gates passing, AICLK never below 1281 MHz, run with `TT_RELION_SRV_HEAP=1` and `TT_RELION_MODEL_PAD=1`) was not built from an ordered list of these files. Its tree was patched in
place over many passes, and several patches were cut against intermediate states, so no order of the files
reproduces it. `trees/galaxy-host-opt-7f45a711.patch` is that whole tree as one diff against RELION `7f45a711`
(5.0.1-17), checked to reproduce it file for file. `perf/rlx/build_relion_galaxy.sh <relion repo> <out>` applies
it, copies `src_acc_tt/`, and builds `refine_mpi` with the measured flags (Release, `-O3`, `ALTCPU=ON`, `TT=ON`,
`-march=native -DTT_BP_AVX512`). Build it on the machine that runs it: `-march=native` targets that CPU. The
individual patch files stay as the documentation of each change; `perf/rlx/build_relion.sh` is the older
ordered series.

## Run

```sh
export PYTHONPATH=/path/to/tt-cryo
export TT_RELION_BACKEND=torch        # or ttnn
mpirun -n 3 -x PYTHONPATH -x TT_RELION_BACKEND \
    build/bin/relion_refine_mpi --cpu --j 6 ... 
```

`--cpu` is required. Without it RELION uses its plain scalar path and never enters `src/acc` at all,
so the bridge is never called and the run silently produces a pure-CPU answer.

One MPI rank per card. Gold-standard 3D auto-refine needs at least three ranks (a leader plus one
follower per half set), so it needs two cards. RELION's own error message suggests
`--debug_split_random_half` as a single-process escape; that option no longer parses in RELION 5.

Environment read by the Python side:

| variable | meaning |
|---|---|
| `TT_RELION_BACKEND` | `torch` (host, exact, slow) or `ttnn` (device) |
| `TT_RELION_ORI_CHUNK` | orientations per chunk, bounds peak host memory |
| `TT_RELION_CHECK` | keep the computed scores for a residual check |
| `TT_RELION_NICE` | `<n>`: RELION's `--j` threads lower their own priority by n after their first batch, so the device server gets a core when it asks. Default 0: off. |
| `TT_RELION_SERVER_CPUS` | `<taskset list>`, for example `0-15`: the device servers run on these cores only. Set `RLX_RANK_CPUS` (read by `perf/rlx/rank.sh`) to the other cores so RELION's threads stay off them. Default empty: no pinning. |
| `TT_RELION_SWITCH_MS` | `<ms>`: how long a thread may keep the interpreter lock while another asks for it (`sys.setswitchinterval`). Default 0: CPython's 5 ms. Not measured through RELION yet. |
| `TT_RELION_NATIVE` | `1` (default): the bridge itself collects the calls of RELION's `--j` threads into batches and hands each batch to a card with one Python call, so the threads never wait for the interpreter. With 288 threads a rank on 8 cards a global iteration takes 8.2 to 8.7 ms of card time per particle against 10.4, the cards idle 14-19 % of the time against 38 %, and every particle gets the same orientation, origin and Pmax. On 32 cards the E-step of that iteration took 49 to 52 s against 73 to 75 s in the same window. `0`: every thread calls into Python and one of them leads each batch. The record, check and dump diagnostics use the Python path whatever this is set to. |
| `TT_RELION_NATIVE_D2` | `1`: the bridge also sends a rank's d2 batches over its own orientation set to the device server itself (staged shared memory, one socket per chip) instead of calling Python for each batch. Model uploads and the few batches it cannot take still go through Python. Off (`0`) by default. On one Blackhole card, in an iteration of the 105,247-particle job, every particle kept its orientation, origin, Pmax and log-likelihood, the half maps agree at FSC 1.0000, and the batch leader's CPU fell from 1.0 to 0.15 ms a batch (copy 0.59 to 0.47 ms). That card was the bottleneck, so the wall did not move; the gain is for hosts where batch leaders compete for cores. |
| `TT_RELION_READ_THREADS` | `0`: RELION reads all images of a job on one thread before the job's threads start (its own behaviour). Default, with the `relion5-read-threads` patch that `build_relion.sh` applies: each thread reads the image of the particle it takes, so the cards do not wait at every job boundary. On 32 cards the E-step of a global iteration fell from 31.5-33.4 s to 30.3-30.4 s and every particle kept its orientation. |
| `TT_RELION_YIELD_MS` | `<ms>`: threads whose result is in, or that bring a new particle, wait at most this long while a batch leader with a chip reserved sends its batch. Default 250; 0 turns it off. |
| `TT_RELION_STAGE` | `1` (default): a full batch is written to a chip that still runs the batch before it (its own shared segment, the request waiting in the server's pipe), so the server starts it without a thread being woken in between. A batch that is not full waits for an idle chip as before. Warm two-chip runs cut chip idle from 30 ms to 7 ms a batch at batch 96 (144 s to 132-135 s) and from 11 ms to 3 ms at `--j 160` batch 32 (150 s to 143 s, warm it017 93 s to 83 s). Set `0` to turn off. |
| `TT_CRYO_KERNEL_CACHE` / `TT_RELION_KERNEL_CACHE` | `1` (default) or a directory: the chip kernels' sources are copied once to a directory named by their content (`1` = `~/.cache/tt-cryo/kernels`) and read from there. tt-metal keys a kernel build on the source file's path, so without it the first run from every new copy of the tree builds all kernels again (31 to 83 chip seconds of slow batches in one iteration on two chips; 7 s with the cache on a fresh tree). Set `0` to read sources in place. |
| `TT_RELION_SYNC_SLEEP` | `<f>`: the device server sleeps f times a phase's shortest time so far before it waits for the card, instead of holding a host thread busy through the wait. Default `0.85` (cuts coarse server CPU 2.6-3.3x at no wall penalty; set `0` to turn off). |
| `TT_RELION_OZ_ZIG` | `1` (default): zigzag digit-unit order in `oz_fused` so cores share the heavy high-digit units evenly instead of the last cores setting the wall. Cuts global coarse product ~19 % (E-step 146 s to 118 s warm on two chips). Set `0` for plain k-major order. |
| `TT_RELION_CHIP_SHIFT` | The card builds a batch's translated images itself from one upload per particle. `0`: the host builds every (particle, translation) row and uploads all of them (84 MB for a fine batch of 21 particles). 17.5 ms against about 250 ms per 1024-row batch on one Blackhole chip; the rows differ from the host's by 9e-8 rms and RELION assigns the same orientations either way. Default 1. |
| `TT_RELION_PIX_DROP` | `0` hands every pixel to the card. Default: only the pixels RELION weights. RELION passes the whole coarse or fine image and gives the pixels past its resolution limit a weight of exactly zero (21 % of them in the recorded 3D refinement: 1300 points of which 1021 weighted on a 50-pixel coarse pass); they add nothing to any sum |
| `TT_RELION_OWN_FORM` | `1` scores every per-particle orientation batch with `Resident.d2_own`; an integer `>= 2` (e.g. `1500`) auto-gates `d2_own` to batches whose orientation union is at least that wide and balanced (`On <= 1024`, `N * On <= 2 * O_union`), keeping small fine passes on `d2` and moving large local/final coarse passes to `d2_own`. Off (`0`) by default |
| `TT_RELION_OWN_DIRECT` | `1`: `d2_own` computes `sum w |ref - img|^2` in float32 on the core that projects the reference, as one program over all orientations of a batch, with no digit product. With it any non-zero `TT_RELION_OWN_FORM` sends every batch of per-particle orientation sets to `d2_own`. `TT_RELION_OWN_FOLD=1` adds the per-pixel-lane sums on the card as well, so 256 bytes per orientation come back. Both off (`0`) by default. In a late local iteration (0.234 deg, 8 cards, state of the 105,247-particle job) the two together take 28.7 ms of card time per particle against 74.3 without, and 2 of 13,156 particles change orientation, which is what two runs of the same code differ by. In the last iteration, at the full image size and with `TT_RELION_CHIP_TABLE=1`, the same 8 cards take 47.5 to 53.5 ms per particle over three runs against 157.9, the three runs give every particle the same orientation, and the final maps agree with the digit form's at every resolution (FSC 1.0000). A particle that arrives alone in a batch takes this form too (46.4 ms per particle in that last iteration, orientations unchanged) |
| `TT_RELION_CHIP_TABLE` | `1`: the card builds the reference's lookup table from the model itself, so the host sends 8 bytes per voxel and not 64. Off (`0`) by default. For the model of a late local iteration one card has its table after 1.4 s against 9.1 s, with the same results on every replayed call. Through RELION on 8 cards that iteration then takes 23.1 ms of card time per particle against 28.7, and no particle changes orientation. It matters most with many cards on one host: in the 32-card job each card waited 172 s on average for its table in the last iteration |
| `TT_RELION_OP_THREADS` | host threads that build a batch's image operand in the device server (default 4) |

## Two CPU fixes that need no Tenstorrent hardware

Both apply to a clean `ver5.0` checkout on their own and leave every output bit-identical. Together
they make the RELION-5 tutorial auto-refinement 2.2x faster on CPU (878.18 s to 399.22 s wall), and
the final map is the same to the last digit (4.033896 Å post-processed).

- `relion5-coarse-blocking.patch`: a one-line fix in `src/acc/acc_helper_functions_impl.h`. The
  remainder of the coarse orientation loop is taken modulo a pixel block size instead of the
  orientation block size, so for most jobs the blocked kernel never runs. RELION's coarse pass gets
  2.985x faster. The CUDA path has the same line.
- `relion5-nonzeroprob.patch`: caches the per-sampling constants in
  `HealpixSampling::selectOrientationsWithNonZeroPriorProbability`, 54x faster for that function.

```sh
cd relion && git apply /path/to/relion5-coarse-blocking.patch /path/to/relion5-nonzeroprob.patch
```

## A RELION bug that halves the final map of a large CPU job

`relion5-mpi-block.patch` changes two constants in `src/mpi.cpp`. A CPU build (`-DALTCPU=ON`) sends large MPI
messages in blocks of 4 GiB and passes the block's byte count to `MPI_Send` as an `int`, which makes it 0. In the
last iteration of an auto-refine run with `--dont_combine_weights_via_disc` the second half's sums go to the
first in one such message, so once they pass 4 GiB (box 360 at `--pad 2` is 4.23 GiB) `run_class001.mrc` is
reconstructed from half 1 alone. The half maps, the resolution and `relion_postprocess` are not affected. The patch
caps the block at 1 GiB; `MAX_MPI_P2P_BLOCK=1073741824` in the environment does the same for an unpatched binary.
`perf/rlx/build_relion.sh` always applies it.

The check is a 300-particle auto-refine on the CPU (`results/e2e_full/join_repro.sh`, 10 minutes an arm, graded by
`gate4.py` beside it). At the 30th shell the final map correlates 0.64 with half 1 and 0.02 with half 2 on an
unpatched binary at 3 and at 5 ranks, and 0.46 and 0.42 with the block capped; the half maps are the same in all
three (`join_repro.out`).

## Particle preparation

Before RELION scores a particle it shifts and normalises the image, applies the soft mask, takes the Fourier
transform of the masked and of the unmasked image, sums the power spectrum and fills the CTF image. On a 360 pixel
box that is 5 to 6 ms of CPU per particle in every iteration, which is most of what a rank's CPU does once the
scoring runs on chips.

`relion5-prep.patch` with `src_acc_tt/tt_prep.{h,cpp}` does the same work in about 1 ms. Mask weights, shell
indices and FFT plans are built once per box size instead of once per particle, the transforms run as a row pass
and a column pass that stops at the columns RELION keeps, the shift reads the preread single-precision image
directly, and the CTF is filled a row at a time. RELION's work is kept in full: soft mask with its background
fill, both transforms, power spectrum and the high-resolution sum.

It handles 2D images in an even square box with `--zero_mask`. Helices, tomography and anything else take
RELION's own code. Apply it after `relion5-tt.patch` and `relion5-estep-profile.patch`
(`perf/rlx/build_relion.sh` has the order).

| variable | meaning |
|---|---|
| `TT_RELION_PREP=0` | use RELION's own code |
| `TT_RELION_PREP_WISDOM=<prefix>` | where the measured FFT plans are kept, one file per box size (`<prefix>.<box>`, default `~/.cache/tt-relion/fftw`); `0` uses estimated plans like RELION, slower |
| `TT_RELION_RECORD_PREP=<dir>` | write inputs and outputs of the first particles for `perf/rlx/prep/check_prep.py` |

Numbers and the float64 check: [`docs/particle-prep.md`](../../docs/particle-prep.md).

## Weighted sums

After scoring, RELION adds each particle to the sums the reconstruction is made from (`storeWeightedSums`): it
projects the reference again for the orientations of the fine pass, forms the weighted image sums and splats them
into the 3D volume. Once the scoring runs on chips this is one of the largest CPU stages of a rank. Four patches
cut it without changing what is summed:

- `relion5-sums-sparse.patch`: the two kernels skip orientations and translations that have no weight above
  RELION's own significance threshold. RELION adds nothing for them either, it only does the arithmetic first.
  Outputs are the same bits.
- `relion5-sums-memory.patch`: the back-projected volume is one block with real part, imaginary part and weight of
  a voxel side by side, on 2 MB pages, instead of three arrays; the reference volume is on 2 MB pages too. Same
  adds in the same order, same bits.
- `relion5-sums-defer.patch` (needs `relion5-sums-memory.patch`): the back-projection appends its pixels to a log
  and applies the log in batches sorted by region of the volume. The adds reach a voxel in another order, so half
  maps agree to rounding (relative L2 3e-8, the same as two runs of unpatched RELION with more than one thread)
  and poses are identical. Up to eight threads apply a batch each at the same time, each holding the slab of z
  planes it writes, so one rank's splat is not limited to one core. It takes about 100 MB per rank and applying thread.
- `relion5-sums-shared.patch` (opt-in, `SUMS_SHARED=1` at build; needs the whole default series): in a search
  without orientation priors all particles share one grid of rotation matrices and the splat is linear, so the
  back-projection adds each (particle, orientation) image to a row per matrix and splats each row once when the
  volume is read. Same products in another order; float64 form in `tt_relion/sums.py` (`backproject_shared`).
  One iteration over 2,709 particles against the default series: poses identical, half maps 1 - correlation
  6e-11, and 2.6e-5 smaller overall. That scale is RELION's float32 volume sum, not the patch: with the volume
  and the rows summed in double, the patched and the unpatched build agree to relative L2 8.6e-9, the float32
  patched build sits 7.3e-7 from that and unpatched float32 RELION 2.8e-5. Small weights added one by one to a
  large float32 voxel are partly lost, and a row adds a matrix's particles together first. The loss grows with
  the particle count: on the 105,247-particle iteration the patched float32 maps are within 8e-6 of the
  double-sum maps and unpatched RELION is 9.2e-4 away, 8.6e-4 of it one overall scale.
  `TT_RELION_SUMS_SHARED=0` turns it off, `TT_RELION_SUMS_SHARED_MB` caps the rows.
- `relion5-ref-cache.patch` (opt-in, `REF_CACHE=1` at build; needs `relion5-sums-shared.patch`): on the same
  shared grid the weighted sums keep the reference projection of each rotation matrix, so a matrix is projected
  once per iteration and rank instead of once per particle that uses it. The stored row comes from the same
  kernel code. Half maps agree with the shared-orientation build to rounding (relative L2 2e-8), poses are
  identical. `TT_RELION_REF_CACHE=0` turns it off, `TT_RELION_REF_CACHE_MB` caps the rows.
- `relion5-sums-z.patch` (opt-in, `SUMS_Z=1` at build; needs `relion5-ref-cache.patch`): the weighted average
  and the back-projection each walked every significant (orientation, translation) pair of a particle and
  shifted the image per pair. All of their sums are linear in Z, the weighted sum of the translation phases of
  one orientation, so both now make Z once per orientation and apply the image, the reference and the CTF to it
  once. The phase factors in x and y separate, so Z costs one pass per distinct y shift, not one per pair. Every
  significant pair still enters with its own weight. The float32 operations run in another order, so the sums
  are not equal to the bit: against the float64 form (`tt_relion/sums.py`) the worst relative error over 12
  wide recorded particles is 3.6e-7, where RELION's own loops read 2.7e-6. On the widest particle of that
  subset (652,256 significant pairs) it is 4.5e-6 against RELION's 1.1e-3, which is why `_rlnNormCorrection`
  of a few very wide particles moves in the fourth digit. `TT_RELION_SUMS_Z=0` turns it off.
- `relion5-sums-prefetch.patch`: the projection asks for the reference lines of an image row before it
  interpolates the row. Same bits.

On the 360 pixel dev cell, global-search iteration, scoring on 4 chips with 5 ranks of 40 threads, the stage costs
7.05 ms of CPU per particle with the first patch alone, 3.99 ms with the first three (back-projection 4.23 to
1.09 ms) and 3.00 ms with all four (projection and image sums 2.44 to 1.63 ms); poses equal the CPU run's in all
13,156 particles every time. Without any of them the same stage read 20.0 ms in an 8-chip run. On RELION's CPU
path, two arms side by side at one load: 12.9 ms without, 4.3 ms with the first two.

`relion5-plan-cache.patch` is a fifth, outside that stage: in a search without orientation priors RELION builds
the same coarse orientation list and its Euler matrices (36,864 orientations at healpix order 3) for every
particle. The patch keeps the last few lists together with every input they were built from and copies one when
a call brings the same inputs. Same bits (a check mode builds every reused list again and compares), and the
step costs 0.16 ms of CPU per particle on the dev cell where it cost 2.0 ms.

| variable | meaning |
|---|---|
| `TT_RELION_SPLAT_DEFER=0` | RELION's direct splat instead of the log |
| `TT_RELION_SPLAT_BATCH=<pixels>` | pixels that wait in the log before a batch is applied (default 4,194,304) |
| `TT_RELION_SPLAT_FLUSHERS=<n>` | threads that may apply a batch at the same time (default 8; 1 = one after another) |
| `TT_RELION_SPLAT_CHIP=<size>` | experimental, needs `relion5-splat-chip.patch`: from this image size on the chips do the back-projection and the volume is read back once an iteration (unset = off). Each device server keeps one volume, so two ranks must not share a chip with this set. Same poses, but slower today, see `results/late/arms_lg_lh.txt` |
| `TT_RELION_SPLAT_CHIP_BATCH=<n>` | orientations sent to a chip at a time (default 2,048), with at most half as many images |
| `TT_RELION_SPLAT_CHIP_FLYING=<n>` | experimental: while n batches of a rank are with the chips, the host back-projects the next particle itself, so both work (unset = the chips take every particle) |
| `TT_RELION_PLAN_CACHE=0` | build the orientation list for every particle, as RELION does |
| `TT_RELION_PLAN_CACHE=2` | build every reused list again and stop if it is not the same bits |

`perf/rlx/build_relion.sh` applies all of them in order; `SUMS_SPARSE=0`, `SUMS_MEMORY=0`, `SUMS_DEFER=0`,
`SUMS_PREFETCH=0` and `PLAN_CACHE=0` leave one out. `relion5-sums-record.patch` with
`src_acc_tt/tt_sums_record.{h,cpp}` records the stage's inputs and outputs for the float64 reference in
`tt_relion/sums.py` (`perf/rlx/wsum/check_sums.py`) and is not needed to run.

`relion5-estep-profile.patch` adds the timers used to measure the expectation step and is not needed
to run.

## License

Everything in this directory modifies or links into RELION and is GPL-2.0, like RELION itself. See
`LICENSE` here. The rest of the repository is MIT.

