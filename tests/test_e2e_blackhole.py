"""End-to-end release rehearsal tests (host-safe AX/live regressions + Blackhole hardware E2E).

Run host-safe regression tests:
    pytest -q tests/test_e2e_blackhole.py

Run full Blackhole hardware E2E rehearsal (pinned to your leased chip):
    TT_VISIBLE_DEVICES=2 TT_MICROSCOPY_DEVICE_TESTS=1 pytest -q tests/test_e2e_blackhole.py
"""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tt_microscopy.cli import main
from tt_microscopy.io.mrc import write_mrc
from tt_microscopy.io.star import StarBlock, write_star
from tt_microscopy.live.config import LiveConfig
from tt_microscopy.live.pipeline import LiveSession
from tt_microscopy.live.server import LiveDashboardServer
from tt_microscopy.live.stages import LiveStageExecutor
from tt_microscopy.pipeline.runner import plan_pipeline

DEVICE_TESTS = os.environ.get("TT_MICROSCOPY_DEVICE_TESTS") == "1"
ENVELOPE_KEYS = (
    "ok",
    "schema_version",
    "command",
    "subcommand",
    "exit_code",
    "data",
    "qc_verdict",
    "next_actions",
    "warnings",
    "error",
    "remediation",
)


def _active_chip() -> int:
    raw = os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0].strip()
    return int(raw) if raw.isdigit() else 0


def _make_realistic_movie(
    seed: int,
    *,
    n_frames: int = 8,
    h: int = 512,
    w: int = 512,
    pixel_size: float = 1.0,
    defocus_a: float = 15000.0,
) -> np.ndarray:
    """Generate a drifted synthetic cryo-EM movie stack with Thon-ring CTF and particle blobs."""
    rng = np.random.default_rng(seed)
    clean = np.zeros((h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(20):
        cy = rng.uniform(48, h - 48)
        cx = rng.uniform(48, w - 48)
        sigma = rng.uniform(6.0, 9.0)
        amp = rng.uniform(1.8, 3.0)
        clean += amp * np.exp(-0.5 * (((yy - cy) / sigma) ** 2 + ((xx - cx) / sigma) ** 2)).astype(np.float32)

    bg = rng.standard_normal((h, w)).astype(np.float32)
    fy = np.fft.fftfreq(h, d=pixel_size)[:, None]
    fx = np.fft.rfftfreq(w, d=pixel_size)[None, :]
    f2 = fx * fx + fy * fy
    lam = 0.01969  # 300 kV electron wavelength in Angstroms
    chi = math.pi * lam * defocus_a * f2 - 0.5 * math.pi * 2.7e7 * (lam**3) * (f2**2)
    ctf = np.sin(chi).astype(np.float32)
    bg_ctf = np.fft.irfft2(np.fft.rfft2(bg) * (0.25 + 0.75 * np.abs(ctf)), s=(h, w)).astype(np.float32)
    signal = clean + 0.8 * bg_ctf

    sig_fft = np.fft.rfft2(signal)
    fy_px = np.fft.fftfreq(h)[:, None]
    fx_px = np.fft.rfftfreq(w)[None, :]
    frames = np.empty((n_frames, h, w), dtype=np.float32)
    for t in range(n_frames):
        dx = 0.65 * t
        dy = -0.45 * t
        ramp = np.exp(-2j * np.pi * (dx * fx_px + dy * fy_px))
        shifted = np.fft.irfft2(sig_fft * ramp, s=(h, w)).astype(np.float32)
        frames[t] = shifted + 0.35 * rng.standard_normal((h, w)).astype(np.float32)
    return frames


def _png_dimensions_and_std(png_bytes: bytes) -> tuple[int, int, float]:
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    idat = bytearray()
    w = h = 0
    while pos < len(png_bytes):
        length, ctype = struct.unpack(">I4s", png_bytes[pos : pos + 8])
        cdata = png_bytes[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            w, h = struct.unpack(">II", cdata[:8])
        elif ctype == b"IDAT":
            idat.extend(cdata)
    raw = zlib.decompress(bytes(idat))
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(h, w + 1)[:, 1:]
    return w, h, float(arr.std())


def _run_live_rehearsal_in_process(movies_dir: Path, live_out: Path, chip: int) -> None:
    """Execute the full live streaming + HTTP QC rehearsal inside an isolated child process."""
    clocks: list[int] = []
    stop_clk = threading.Event()
    sysfs_clk = Path(f"/sys/class/tenstorrent/tenstorrent!{chip}/tt_aiclk")

    def _sample_clk() -> None:
        while not stop_clk.is_set():
            try:
                clocks.append(int(sysfs_clk.read_text().strip()))
            except OSError:
                pass
            time.sleep(0.2)

    clk_thread = threading.Thread(target=_sample_clk, daemon=True)
    clk_thread.start()

    cfg = LiveConfig(
        watch_dir=movies_dir,
        out_dir=live_out,
        pixel_size=1.0,
        devices=[chip],
        host="127.0.0.1",
        port=0,
        denoise=True,
        denoise_model="unet-small",
        pick_model="resnet8_u64",
        pick_scale=4,
        pick_threshold=-2.0,
        backend="ttnn",
        motioncorr_backend="blackhole",
        poll_interval_s=0.3,
        stable_seconds=0.2,
        class2d_min_particles=999999,
    )
    session = LiveSession(cfg)
    server = LiveDashboardServer(session, host="127.0.0.1", port=0)
    url = server.start()

    def _get(path: str) -> tuple[int, bytes]:
        with urllib.request.urlopen(url + path, timeout=15) as r:
            return r.status, r.read()

    def _post_json(path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(
            url + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    try:
        session.start()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 120:
            _, raw_st = _get("/api/status")
            st = json.loads(raw_st.decode("utf-8"))
            if st["stats"]["done_movies"] + st["stats"]["failed_movies"] >= 3:
                break
            time.sleep(0.4)

        stop_clk.set()
        clk_thread.join(timeout=2)
        assert clocks and max(clocks) >= 1300, f"Expected active AICLK >= 1300 MHz, got {clocks}"
        assert len(session.executor._mc_engines) >= 1

        sc, html_raw = _get("/")
        assert sc == 200
        assert "\u2014" not in html_raw.decode("utf-8")

        sc, status_raw = _get("/api/status")
        assert sc == 200
        status = json.loads(status_raw.decode("utf-8"))
        assert status["stats"]["done_movies"] == 3
        assert status["stats"]["failed_movies"] == 0

        sc, verdict_raw = _get("/api/qc-verdict")
        assert sc == 200
        verdict = json.loads(verdict_raw.decode("utf-8"))
        assert verdict["ok"] is True

        sc, exp_raw = _get("/api/exposures")
        assert sc == 200
        exps = json.loads(exp_raw.decode("utf-8"))
        assert exps["total"] == 3
        first = exps["exposures"][0]["movie_id"]
        assert exps["exposures"][0]["total_motion_a"] > 1.0

        for mode in ("raw", "denoised", "fft"):
            sc, png = _get(f"/api/exposures/{first}/image?mode={mode}")
            assert sc == 200
            w, h, std = _png_dimensions_and_std(png)
            assert w > 0 and h > 0 and std > 1.0

        sc, picks_raw = _get(f"/api/exposures/{first}/picks")
        assert sc == 200
        picks = json.loads(picks_raw.decode("utf-8"))
        assert picks["width"] == 512 and picks["height"] == 512
        for x_f, y_f, _score in picks["picks"]:
            assert 0.0 <= x_f <= 1.0 and 0.0 <= y_f <= 1.0

        sc, cls_raw = _get("/api/classes?include_images=0")
        assert sc == 200
        cls = json.loads(cls_raw.decode("utf-8"))
        assert "classes" in cls

        sc, thr_tight = _post_json("/api/qc-thresholds", {"max_ctf_res_a": 1.0, "min_ctf_res_a": None})
        assert sc == 200 and thr_tight["kept"] == 0 and thr_tight["rejected"] == 3
        sc, thr_open = _post_json("/api/qc-thresholds", {"max_ctf_res_a": 12.0, "min_ctf_res_a": None})
        assert sc == 200 and thr_open["kept"] == 3 and thr_open["rejected"] == 0

        sc, ov_rej = _post_json(f"/api/exposures/{first}/override", {"override": "reject"})
        assert sc == 200 and ov_rej["movie"]["qc_pass"] is False and ov_rej["counts"]["kept"] == 2
        sc, ov_keep = _post_json(f"/api/exposures/{first}/override", {"override": "keep"})
        assert sc == 200 and ov_keep["movie"]["qc_pass"] is True and ov_keep["counts"]["kept"] == 3
        sc, ov_auto = _post_json(f"/api/exposures/{first}/override", {"override": "auto"})
        assert sc == 200 and ov_auto["movie"]["qc_override"] is None
    finally:
        stop_clk.set()
        server.stop()
        session.stop()


# ---- Host-safe regression tests (always run in `pytest tests/`) ----


def test_error_envelope_includes_remediation_and_real_subcommand(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_bad = main(["doctor", "--bogus-flag", "--json"])
    assert rc_bad == 2
    bad = json.loads(capsys.readouterr().out)
    for key in ENVELOPE_KEYS:
        assert key in bad
    assert bad["ok"] is False
    assert bad["exit_code"] == 2
    assert bad["subcommand"] == "doctor"
    assert bad["remediation"] and "schema doctor --json" in bad["remediation"]

    rc_miss = main(
        [
            "motioncorr",
            "--i",
            str(tmp_path / "missing.mrc"),
            "--o",
            str(tmp_path / "out"),
            "--backend",
            "cpu",
            "--json",
        ]
    )
    assert rc_miss == 2
    miss = json.loads(capsys.readouterr().out)
    for key in ENVELOPE_KEYS:
        assert key in miss
    assert miss["ok"] is False
    assert miss["exit_code"] == 2
    assert miss["subcommand"] == "motioncorr"
    assert miss["remediation"]


def test_json_stdout_redirection_isolates_native_fd1_logs() -> None:
    script = (
        "import os\n"
        "from tt_microscopy.ax import redirect_c_stdout_to_stderr_for_json, emit_output\n"
        "redirect_c_stdout_to_stderr_for_json()\n"
        "os.write(1, b'2026-12-06 | info | UMD | simulated native log on fd 1\\n')\n"
        "emit_output('doctor', {'status': 'ok', 'devices': []}, as_json=True, text_lines=[])\n"
        "os.write(1, b'2026-12-06 | info | UMD | simulated atexit destructor log\\n')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    assert parsed["ok"] is True
    assert parsed["subcommand"] == "doctor"
    assert "simulated native log on fd 1" in proc.stderr
    assert "simulated atexit destructor log" in proc.stderr


def test_plan_pipeline_routes_motioncorr_to_native_engine(tmp_path: Path) -> None:
    bh_plan = plan_pipeline("movies.star", tmp_path / "bh", stages=["motioncorr"], preset="workstation", chip=2)
    step = bh_plan.steps[0]
    assert step.device == "blackhole"
    assert step.command[:5] == ["tt-microscopy", "motioncorr", "--backend", "blackhole", "--chip"]
    assert step.command[5] == "2"

    cpu_plan = plan_pipeline("movies.star", tmp_path / "cpu", stages=["motioncorr"], preset="cpu")
    cpu_step = cpu_plan.steps[0]
    assert cpu_step.device == "cpu"
    assert cpu_step.command[:4] == ["tt-microscopy", "motioncorr", "--backend", "cpu"]


def test_live_preopen_devices_invoked_on_calling_thread(tmp_path: Path) -> None:
    watch = tmp_path / "watch"
    watch.mkdir()
    cfg = LiveConfig(
        watch_dir=watch,
        out_dir=tmp_path / "out",
        devices=[2],
        backend="cpu",
        motioncorr_backend="numpy",
    )
    called: list[tuple[int, list[int]]] = []

    class _TrackingExecutor(LiveStageExecutor):
        def preopen_devices(self, chips: list[int]) -> list[int]:
            called.append((threading.get_ident(), list(chips)))
            return []

    session = LiveSession(cfg, executor=_TrackingExecutor(cfg))
    main_tid = threading.get_ident()
    session.start()
    try:
        assert called == [(main_tid, [2])]
    finally:
        session.stop()


# ---- Real Blackhole hardware E2E tests (TT_MICROSCOPY_DEVICE_TESTS=1) ----


@pytest.mark.skipif(not DEVICE_TESTS, reason="Set TT_MICROSCOPY_DEVICE_TESTS=1 for Blackhole E2E tests")
def test_blackhole_live_streaming_and_web_qc_endpoints(tmp_path: Path) -> None:
    chip = _active_chip()
    movies_dir = tmp_path / "movies"
    movies_dir.mkdir()
    for i, df in enumerate([14000.0, 18000.0, 22000.0], start=1):
        write_mrc(movies_dir / f"foilhole_{i:03d}.mrc", _make_realistic_movie(200 + i, defocus_a=df), voxel_size=1.0)

    # Run in an isolated subprocess so UMD's process-level chip mutex is released cleanly
    # at child exit (and also verifies zero atexit SIGABRT on live shutdown).
    live_out = tmp_path / "live_out"
    code = (
        "from pathlib import Path\n"
        "from tests.test_e2e_blackhole import _run_live_rehearsal_in_process\n"
        f"_run_live_rehearsal_in_process(Path({str(movies_dir)!r}), Path({str(live_out)!r}), {chip})\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, f"Live subprocess failed rc={proc.returncode}\nstderr:\n{proc.stderr[-1500:]}"


@pytest.mark.skipif(not DEVICE_TESTS, reason="Set TT_MICROSCOPY_DEVICE_TESTS=1 for Blackhole E2E tests")
def test_blackhole_agent_cli_json_dogfood_and_resume(tmp_path: Path) -> None:
    chip = _active_chip()
    movies_dir = tmp_path / "movies"
    movies_dir.mkdir()
    movie_path = movies_dir / "foilhole_001.mrc"
    write_mrc(movie_path, _make_realistic_movie(301, defocus_a=15000.0), voxel_size=1.0)
    movies_star = tmp_path / "movies.star"
    write_star(
        movies_star,
        [
            StarBlock(
                name="movies",
                columns=["_rlnMicrographMovieName", "_rlnOpticsGroup"],
                rows=[{"_rlnMicrographMovieName": str(movie_path), "_rlnOpticsGroup": 1}],
            )
        ],
    )

    vol_path = tmp_path / "half1.mrc"
    rng = np.random.default_rng(7)
    zz, yy, xx = np.mgrid[0:128, 0:128, 0:128]
    r = np.sqrt((zz - 64) ** 2 + (yy - 64) ** 2 + (xx - 64) ** 2)
    vol = (np.exp(-0.5 * ((r - 22.0) / 7.0) ** 2) + 0.1 * rng.standard_normal((128, 128, 128))).astype(np.float32)
    write_mrc(vol_path, vol, voxel_size=1.5)

    def _run_cli(args: list[str], expect_rc: int = 0) -> dict[str, Any]:
        proc = subprocess.run(
            [sys.executable, "-m", "tt_microscopy.cli", *args],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        assert proc.returncode == expect_rc, f"args={args} rc={proc.returncode} stderr={proc.stderr[-500:]}"
        data = json.loads(proc.stdout)
        for key in ENVELOPE_KEYS:
            assert key in data, f"Missing {key} in {args}"
        assert data["exit_code"] == expect_rc
        assert data["ok"] == (expect_rc == 0)
        return data

    _run_cli(["schema", "--json"])
    doc = _run_cli(["doctor", "--json"])
    assert len(doc["data"]["devices"]) >= 1

    mc_out = tmp_path / "out_mc"
    _run_cli(
        [
            "motioncorr",
            "--i",
            str(movie_path),
            "--o",
            str(mc_out),
            "--backend",
            "blackhole",
            "--chip",
            str(chip),
            "--patch-x",
            "1",
            "--patch-y",
            "1",
            "--json",
        ]
    )

    den_out = tmp_path / "out_den"
    _run_cli(
        [
            "denoise",
            "--i",
            str(mc_out / "foilhole_001_aligned.mrc"),
            "--o",
            str(den_out),
            "--backend",
            "ttnn",
            "--model",
            "unet-small",
            "--patch-size",
            "512",
            "--padding",
            "64",
            "--chip",
            str(chip),
            "--json",
        ]
    )

    pick_out = tmp_path / "out_pick"
    _run_cli(
        [
            "pick",
            "--i",
            str(den_out / "foilhole_001_aligned_denoised.mrc"),
            "--o",
            str(pick_out),
            "--backend",
            "ttnn",
            "--model",
            "resnet8_u64",
            "--scale",
            "4",
            "--threshold",
            "-2.0",
            "--chip",
            str(chip),
            "--json",
        ]
    )

    blush_out = tmp_path / "out_blush" / "denoised.mrc"
    _run_cli(
        [
            "blush",
            "--i",
            str(vol_path),
            "--o",
            str(blush_out),
            "--backend",
            "ttnn",
            "--chip",
            str(chip),
            "--json",
        ]
    )
    assert blush_out.is_file()

    run_out = tmp_path / "out_run"
    r1 = _run_cli(
        [
            "run",
            "--i",
            str(movies_star),
            "--o",
            str(run_out),
            "--stages",
            "motioncorr,denoise,pick",
            "--chip",
            str(chip),
            "--resume",
            "--json",
        ]
    )
    assert r1["executed"] == ["motioncorr", "denoise", "pick"]
    assert r1["skipped_resumed"] == []

    r2 = _run_cli(
        [
            "run",
            "--i",
            str(movies_star),
            "--o",
            str(run_out),
            "--stages",
            "motioncorr,denoise,pick",
            "--chip",
            str(chip),
            "--resume",
            "--json",
        ]
    )
    assert r2["executed"] == []
    assert r2["skipped_resumed"] == ["motioncorr", "denoise", "pick"]

    err_missing = _run_cli(
        ["motioncorr", "--i", str(tmp_path / "missing.mrc"), "--o", str(tmp_path / "err"), "--backend", "cpu", "--json"],
        expect_rc=2,
    )
    assert err_missing["remediation"]

    err_flag = _run_cli(["doctor", "--bogus-flag", "--json"], expect_rc=2)
    assert err_flag["subcommand"] == "doctor"
    assert err_flag["remediation"]
