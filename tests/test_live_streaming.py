"""Unit and integration tests for ``tt-cryo live`` streaming pipeline and QC dashboard."""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from tt_cryo.cli import main as cli_main
from tt_cryo.io.mrc import write_mrc
from tt_cryo.io.star import read_star
from tt_cryo.live import (
    DeviceScheduler,
    LiveConfig,
    LiveDashboardServer,
    LiveSession,
    LiveStateStore,
    StableFileWatcher,
    build_lane_assignment,
    encode_grayscale_png,
    export_star_files,
    parse_devices_arg,
    render_mrcs_gallery,
)


def _make_synthetic_movie(path: Path, *, seed: int = 0, frames: int = 4, size: int = 128) -> Path:
    """Create a realistic multi-frame cryo-EM movie stack with Gaussian blobs and small drift."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, 0.35, size=(size, size)).astype(np.float32)

    # Place distinct synthetic particles so DoG/template picking finds clear peaks
    yy, xx = np.mgrid[:size, :size]
    for py, px in [
        (32, 32), (32, 64), (32, 96),
        (64, 32), (64, 64), (64, 96),
        (96, 32), (96, 64), (96, 96),
        (48, 48), (48, 80), (80, 48), (80, 80),
    ]:
        base += 3.5 * np.exp(-((yy - py) ** 2 + (xx - px) ** 2) / (2.0 * 3.0 * 3.0)).astype(np.float32)

    stack = np.empty((frames, size, size), dtype=np.float32)
    for f in range(frames):
        # Introduce integer-pixel drift across frames
        shifted = np.roll(np.roll(base, shift=f, axis=0), shift=-f, axis=1)
        stack[f] = shifted + rng.normal(0.0, 0.15, size=(size, size)).astype(np.float32)

    write_mrc(path, stack, voxel_size=1.0)
    return path


# ---- 1. File Watcher Stability ----


def test_stable_file_watcher_waits_for_size_stability(tmp_path: Path) -> None:
    watch = tmp_path / "incoming"
    watch.mkdir()
    now = [100.0]

    watcher = StableFileWatcher(watch, stable_seconds=2.0, clock=lambda: now[0])

    # Partial/hidden/empty files are ignored
    (watch / ".hidden.mrc").write_bytes(b"1234")
    (watch / "copying.mrc.tmp").write_bytes(b"1234")
    (watch / "empty.eer").write_bytes(b"")
    movie = watch / "foil_001.mrc"
    movie.write_bytes(b"chunk1")

    assert watcher.poll() == []
    assert watcher.pending_stability_count == 1

    # File still growing -> stability timer resets
    now[0] += 1.5
    movie.write_bytes(b"chunk1_chunk2")
    assert watcher.poll() == []
    assert watcher.pending_stability_count == 1

    # 1.5 s after last write -> still below 2.0 s
    now[0] += 1.5
    assert watcher.poll() == []

    # 2.1 s after last write -> emitted once
    now[0] += 0.6
    ready = watcher.poll()
    assert len(ready) == 1
    assert ready[0][0] == "foil_001.mrc"
    assert watcher.pending_stability_count == 0

    # Subsequent polls do not re-emit
    now[0] += 5.0
    assert watcher.poll() == []


def test_stable_file_watcher_recursive_known_mtime_and_cleanup(tmp_path: Path) -> None:
    """Exercise tt_cryo.live.watcher directly across recursion, known_ids, mtime reset, and cleanup."""
    import os

    from tt_cryo.live.watcher import StableFileWatcher

    # Missing watch directory returns empty without raising
    missing = StableFileWatcher(tmp_path / "does_not_exist", stable_seconds=0.0)
    assert missing.poll() == []

    watch = tmp_path / "watch"
    sub = watch / "grid_a" / "foil_1"
    hidden_dir = watch / ".staging"
    sub.mkdir(parents=True)
    hidden_dir.mkdir(parents=True)

    # Hidden dir and temp/partial suffixes ignored; uppercase extension accepted
    (hidden_dir / "ignored.mrc").write_bytes(b"data")
    (watch / "copy.mrc.part").write_bytes(b"data")
    (watch / "copy.tif.partial").write_bytes(b"data")
    (watch / "copy.mrc.swp").write_bytes(b"data")
    top = watch / "TOP_01.MRC"
    nested = sub / "nested_01.eer"
    known = watch / "already_done.mrc"
    vanish = watch / "vanish.mrc"
    top.write_bytes(b"12345")
    nested.write_bytes(b"67890")
    known.write_bytes(b"known")
    vanish.write_bytes(b"temp")

    # Non-recursive mode sees only top-level unknown movies; known_ids skips already_done.mrc
    now = [10.0]
    nonrec = StableFileWatcher(
        watch,
        stable_seconds=0.0,
        recursive=False,
        known_ids=lambda: {"already_done.mrc"},
        clock=lambda: now[0],
    )
    ready_nonrec = nonrec.poll()
    assert [r[0] for r in ready_nonrec] == ["TOP_01.MRC", "vanish.mrc"]

    # Recursive mode tracks relative POSIX IDs, resets on mtime_ns change, and drops vanished files
    rec = StableFileWatcher(
        watch,
        stable_seconds=2.0,
        recursive=True,
        known_ids=lambda: {"already_done.mrc"},
        clock=lambda: now[0],
    )
    assert rec.poll() == []
    assert rec.pending_stability_count == 3

    # Same-size rewrite with bumped mtime_ns resets stability timer for nested movie
    now[0] += 1.5
    st = nested.stat()
    os.utime(nested, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    vanish.unlink()
    assert rec.poll() == []
    assert rec.pending_stability_count == 2

    # At t=12.0, TOP_01.MRC stabilized (2.0s elapsed); nested_01.eer still has 1.5s left
    now[0] += 0.5
    ready_1 = rec.poll()
    assert [r[0] for r in ready_1] == ["TOP_01.MRC"]
    assert rec.pending_stability_count == 1

    # At t=13.5, nested_01.eer stabilizes and emits with POSIX relative movie_id
    now[0] += 1.5
    ready_2 = rec.poll()
    assert [r[0] for r in ready_2] == ["grid_a/foil_1/nested_01.eer"]
    assert rec.pending_stability_count == 0

    # movie_id_for falls back to basename for paths outside watch_dir
    assert rec.movie_id_for(tmp_path / "outside.mrc") == "outside.mrc"


# ---- 2. QuietBox 2 4-Chip Lane Scheduler ----


def test_device_scheduler_lane_partitions() -> None:
    assert parse_devices_arg("0,1,2,3") == [0, 1, 2, 3]
    assert parse_devices_arg("cpu") == []
    assert parse_devices_arg("1, 1, 0") == [1, 0]

    qb2 = build_lane_assignment([0, 1, 2, 3])
    assert qb2.mode == "quietbox-4chip"
    assert qb2.motioncorr_chips == (0,)
    assert qb2.neural_chips == (1,)
    assert qb2.class2d_chips == (2, 3)

    dual = build_lane_assignment([0, 1])
    assert dual.mode == "dual-chip"
    assert dual.motioncorr_chips == (0,)
    assert dual.neural_chips == (0,)
    assert dual.class2d_chips == (1,)

    single = build_lane_assignment([2])
    assert single.mode == "single-chip"
    assert single.motioncorr_chips == (2,)
    assert single.neural_chips == (2,)
    assert single.class2d_chips == (2,)

    cpu = build_lane_assignment([])
    assert cpu.mode == "cpu-only"
    assert cpu.motioncorr_chips == ()

    sched = DeviceScheduler([0, 1, 2, 3])
    c_mc = sched.acquire("motioncorr")
    c_nn = sched.acquire("pick")
    c_2d_a = sched.acquire("class2d")
    c_2d_b = sched.acquire("class2d")
    assert c_mc == 0
    assert c_nn == 1
    assert {c_2d_a, c_2d_b} == {2, 3}
    snap = sched.snapshot()
    assert snap["mode"] == "quietbox-4chip"
    assert all(ch["busy"] for ch in snap["chips"])
    sched.release(c_mc, 0.5)
    sched.release(c_nn, 0.5)
    sched.release(c_2d_a, 0.5)
    sched.release(c_2d_b, 0.5)
    snap_after = sched.snapshot()
    assert all(not ch["busy"] for ch in snap_after["chips"])


# ---- 3. Crash Recovery & State Persistence ----


def test_state_store_crash_recovery_skips_finished_movies(tmp_path: Path) -> None:
    store = LiveStateStore(tmp_path / "out")
    store.register_movie("m1.mrc", tmp_path / "m1.mrc", 100, 1.0)
    store.register_movie("m2.mrc", tmp_path / "m2.mrc", 100, 2.0)
    store.register_movie("m3.mrc", tmp_path / "m3.mrc", 100, 3.0)

    store.update_movie("m1.mrc", status="done", qc_pass=True, num_particles=42)
    store.update_movie("m2.mrc", status="motioncorr")  # simulates crash mid-flight
    store.update_movie("m3.mrc", status="picking")     # simulates crash mid-flight
    store.close()

    # Reopen store as after restart
    store2 = LiveStateStore(tmp_path / "out")
    recovered = store2.recover_in_flight()
    recovered_ids = [m["movie_id"] for m in recovered]
    assert recovered_ids == ["m2.mrc", "m3.mrc"]
    assert store2.get_movie("m1.mrc")["status"] == "done"
    assert store2.get_movie("m1.mrc")["num_particles"] == 42
    store2.close()


# ---- 4. Pure-Python PNG Class Gallery Renderer ----


def test_png_renderer_and_mrcs_gallery(tmp_path: Path) -> None:
    img = np.linspace(-1.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    png = encode_grayscale_png(img, target_size=48)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png) > 64

    mrcs = tmp_path / "classes.mrcs"
    stack = np.stack([img, -img, np.zeros_like(img)], axis=0)
    write_mrc(mrcs, stack, voxel_size=1.0)
    urls = render_mrcs_gallery(mrcs, target_size=48)
    assert len(urls) == 3
    assert all(u.startswith("data:image/png;base64,") for u in urls)


# ---- 5. Full Pipeline State Transitions + Round 1 -> Round 2 Iterative Loop + STAR Export ----


def test_live_pipeline_iterative_round1_to_round2_and_export(tmp_path: Path) -> None:
    watch = tmp_path / "watch"
    out = tmp_path / "live_out"
    watch.mkdir()

    cfg = LiveConfig(
        watch_dir=watch,
        out_dir=out,
        pixel_size=1.0,
        devices=[],
        backend="cpu",
        small_particle=True,
        box_size=64,
        class2d_k=4,
        class2d_min_particles=10,
        class2d_interval_particles=10,
        rank_threshold=0.2,
        stable_seconds=0.05,
        poll_interval_s=0.05,
    )
    session = LiveSession(cfg)
    try:
        # Round 1 cold picking on first 2 movies
        m1 = _make_synthetic_movie(watch / "movie_001.mrcs", seed=1)
        m2 = _make_synthetic_movie(watch / "movie_002.mrcs", seed=2)
        r1 = session.process_movie_sync("movie_001.mrcs", m1)
        r2 = session.process_movie_sync("movie_002.mrcs", m2)

        assert r1["status"] == "done"
        assert r1["pick_round"] == 1
        assert r1["denoised_path"] is not None
        assert r1["total_motion_a"] > 0.0
        assert len(r1["drift_trajectory"]) == 4
        assert r1["num_particles"] > 0
        assert r2["num_particles"] > 0

        # Trigger Round 1 Class2D + ClassRanker -> advances picker to Round 2
        c2d = session.run_class2d_sync()
        assert c2d["round_num"] == 1
        assert c2d["status"] == "done"
        assert c2d["num_selected_classes"] >= 1
        assert Path(c2d["mrcs_path"]).is_file()

        snap = session.status_snapshot()
        assert snap["session"]["pick_round"] == 2
        assert snap["session"]["small_particle"] is True

        # Round 2 refined picking on movie 3
        m3 = _make_synthetic_movie(watch / "movie_003.mrcs", seed=3)
        r3 = session.process_movie_sync("movie_003.mrcs", m3)
        assert r3["status"] == "done"
        assert r3["pick_round"] == 2
        assert r3["num_particles"] > 0

        # Class gallery renders base64 PNGs
        gal = session.class_gallery()
        assert gal["round_num"] == 1
        assert len(gal["classes"]) >= 2
        assert gal["classes"][0]["image_data_url"].startswith("data:image/png;base64,")

        # Export RELION-5 STAR files
        exp = session.export_star()
        assert exp["num_micrographs"] >= 3
        assert exp["num_particles"] > 0
        assert exp["num_selected_classes"] >= 1

        mic_blocks = read_star(exp["micrographs_ctf_star"])
        assert "optics" in mic_blocks and "micrographs" in mic_blocks
        assert len(mic_blocks["micrographs"].rows) == exp["num_micrographs"]

        part_blocks = read_star(exp["particles_star"])
        assert "optics" in part_blocks and "particles" in part_blocks
        assert len(part_blocks["particles"].rows) == exp["num_particles"]

        sel_blocks = read_star(exp["selected_classes_star"])
        assert "model_classes" in sel_blocks
        assert len(sel_blocks["model_classes"].rows) == exp["num_selected_classes"]
    finally:
        session.stop()


# ---- 6. Live HTTP QC Dashboard API & Controls ----


def test_live_http_dashboard_api_and_controls(tmp_path: Path) -> None:
    watch = tmp_path / "watch"
    out = tmp_path / "out"
    watch.mkdir()

    cfg = LiveConfig(
        watch_dir=watch,
        out_dir=out,
        pixel_size=1.0,
        devices=[],
        backend="cpu",
        port=0,  # ephemeral free port
        box_size=64,
        class2d_k=3,
        class2d_min_particles=10,
        stable_seconds=0.05,
        poll_interval_s=0.05,
    )
    session = LiveSession(cfg)
    server = LiveDashboardServer(session, host="127.0.0.1", port=0)
    url = server.start()
    session.start()

    try:
        # Drop two movies into watched directory and wait for automatic streaming
        _make_synthetic_movie(watch / "stream_01.mrcs", seed=11)
        _make_synthetic_movie(watch / "stream_02.mrcs", seed=12)

        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            with urllib.request.urlopen(f"{url}/api/status", timeout=5.0) as resp:
                st = json.loads(resp.read().decode("utf-8"))
            if st["stats"]["done_movies"] >= 2 and len(st["class2d_rounds"]) >= 1:
                break
            time.sleep(0.15)

        assert st["stats"]["done_movies"] >= 2
        assert len(st["class2d_rounds"]) >= 1

        # HTML dashboard served cleanly
        with urllib.request.urlopen(f"{url}/", timeout=5.0) as resp:
            html = resp.read().decode("utf-8")
        assert "tt-cryo live" in html
        assert "ClassRanker" in html

        # Movies & Classes endpoints
        with urllib.request.urlopen(f"{url}/api/movies", timeout=5.0) as resp:
            mov = json.loads(resp.read().decode("utf-8"))
        assert len(mov["movies"]) >= 2

        with urllib.request.urlopen(f"{url}/api/classes", timeout=5.0) as resp:
            cls = json.loads(resp.read().decode("utf-8"))
        assert cls["round_num"] >= 1
        assert len(cls["classes"]) >= 2

        # Pause / Resume / Small-particle toggle via POST /api/control
        def _post(path: str, payload: dict) -> dict:
            req = urllib.request.Request(
                f"{url}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5.0) as r:
                return json.loads(r.read().decode("utf-8"))

        assert _post("/api/control", {"action": "pause"})["paused"] is True
        assert _post("/api/control", {"action": "resume"})["paused"] is False
        assert _post("/api/control", {"action": "set_small_particle", "enabled": True})["small_particle"] is True

        # Export STAR via POST /api/export-star
        exp = _post("/api/export-star", {})
        assert exp["status"] == "ok"
        assert Path(exp["micrographs_ctf_star"]).is_file()
        assert Path(exp["particles_star"]).is_file()
        assert Path(exp["selected_classes_star"]).is_file()
    finally:
        server.stop()
        session.stop()


# ---- 7. CLI Integration ----


def test_cli_live_dry_run_and_offline_export(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    watch = tmp_path / "watch"
    out = tmp_path / "out"
    watch.mkdir()

    rc = cli_main(
        [
            "live",
            "--watch",
            str(watch),
            "--out",
            str(out),
            "--pixel-size",
            "0.83",
            "--voltage",
            "300",
            "--cs",
            "2.7",
            "--dose",
            "45.0",
            "--devices",
            "0,1,2,3",
            "--small-particle",
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "dry-run"
    assert payload["lanes"]["mode"] == "quietbox-4chip"
    assert payload["lanes"]["motioncorr_chips"] == [0]
    assert payload["lanes"]["neural_chips"] == [1]
    assert payload["lanes"]["class2d_chips"] == [2, 3]
    assert payload["config"]["small_particle"] is True
    assert payload["config"]["denoise"] is True

    # Offline status & export-star against a saved state directory
    store = LiveStateStore(out)
    cfg = LiveConfig(watch_dir=watch, out_dir=out, pixel_size=0.83, devices=[], backend="cpu")
    store.set_meta("config", cfg.to_dict())
    store.write_json_snapshot({"stats": {"done_movies": 0, "total_movies": 0}})
    store.close()

    rc_st = cli_main(["live", "status", "--out", str(out), "--port", "1", "--json"])
    assert rc_st == 0
    st_out = json.loads(capsys.readouterr().out)
    assert "stats" in st_out

    rc_exp = cli_main(["live", "export-star", "--out", str(out), "--port", "1", "--json"])
    assert rc_exp == 0
    exp_out = json.loads(capsys.readouterr().out)
    assert exp_out["status"] == "ok"
    assert Path(exp_out["micrographs_ctf_star"]).is_file()


def test_live_qc_rejection_sse_and_live_cli_controls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    watch = tmp_path / "watch"
    out = tmp_path / "out"
    watch.mkdir()

    cfg = LiveConfig(
        watch_dir=watch,
        out_dir=out,
        pixel_size=1.0,
        devices=[],
        backend="cpu",
        port=0,
        box_size=64,
        stable_seconds=0.05,
        poll_interval_s=0.05,
    )
    # Tighten motion threshold so synthetic drifting movie fails QC
    cfg.qc.max_total_motion_a = 0.5
    session = LiveSession(cfg)
    server = LiveDashboardServer(session, host="127.0.0.1", port=0)
    url = server.start()
    try:
        m_bad = _make_synthetic_movie(watch / "high_drift.mrcs", seed=21, frames=4)
        res = session.process_movie_sync("high_drift.mrcs", m_bad)
        assert res["status"] == "done"
        assert res["qc_pass"] is False
        assert any("motion" in r for r in res["qc_reasons"])

        # Excluded from default export, included with include_rejected=True
        exp_default = session.export_star(include_rejected=False)
        assert exp_default["num_micrographs"] == 0
        exp_all = session.export_star(include_rejected=True)
        assert exp_all["num_micrographs"] == 1

        # Verify SSE /api/events emits a valid JSON status frame
        with urllib.request.urlopen(f"{url}/api/events", timeout=5.0) as resp:
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            line = resp.readline().decode("utf-8")
            assert line.startswith("data: ")
            ev_payload = json.loads(line[len("data: ") :])
            assert ev_payload["stats"]["qc_fail_movies"] == 1

        # CLI status / pause / resume against the live HTTP server
        assert cli_main(["live", "pause", "--url", url, "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["paused"] is True
        assert cli_main(["live", "status", "--url", url, "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["session"]["paused"] is True
        assert cli_main(["live", "resume", "--url", url, "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["paused"] is False
    finally:
        server.stop()
        session.stop()



def test_dashboard_script_parses_and_calls_only_served_routes(tmp_path: Path) -> None:
    """The dashboard is one embedded page; a JS syntax error or a call to a route the server dropped blanks it."""
    import inspect
    import re
    import shutil
    import subprocess

    from tt_cryo.live import server as live_server
    from tt_cryo.live.dashboard import DASHBOARD_HTML

    scripts = re.findall(r"<script>(.*?)</script>", DASHBOARD_HTML, re.S)
    assert scripts, "dashboard has no inline script"
    node = shutil.which("node")
    if node:
        js = tmp_path / "dashboard.js"
        js.write_text("\n".join(scripts))
        r = subprocess.run([node, "--check", str(js)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr

    src = inspect.getsource(live_server)
    served = set(re.findall(r'path == "(/api/[^"]+)"', src))
    prefixes = set(re.findall(r'path\.startswith\("(/api/[^"]+)"\)', src))
    called = set(re.findall(r'["`](/api/[A-Za-z0-9_/-]+)', DASHBOARD_HTML))
    unserved = {p for p in called if p not in served and not any(p.startswith(x) for x in prefixes)}
    assert not unserved, f"dashboard calls routes the server does not serve: {sorted(unserved)}"


def _decode_grayscale_png(png: bytes) -> np.ndarray:
    """Decode an 8-bit grayscale PNG (filter type 0 rows) into a 2D uint8 array."""
    import struct
    import zlib

    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    pos = 8
    width = height = bit_depth = color_type = -1
    idat = bytearray()
    while pos < len(png):
        length = struct.unpack(">I", png[pos : pos + 4])[0]
        ctype = png[pos + 4 : pos + 8]
        data = png[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", data)
        elif ctype == b"IDAT":
            idat.extend(data)
        elif ctype == b"IEND":
            break
    assert bit_depth == 8 and color_type == 0
    raw = zlib.decompress(bytes(idat))
    stride = width + 1
    assert len(raw) == height * stride
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(height, stride)
    assert np.all(rows[:, 0] == 0)
    return rows[:, 1:].copy()


def test_render_micrograph_fft_and_pick_coords(tmp_path: Path) -> None:
    """Exercise tt_cryo.live.render directly: micrograph PNG, FFT spectrum, edge cases, and STAR picks."""
    from tt_cryo.io.star import StarBlock, write_star
    from tt_cryo.live.render import (
        encode_grayscale_png,
        read_pick_coords,
        render_fft_power_spectrum_png,
        render_micrograph_png,
    )

    # encode_grayscale_png: aspect-preserving area downsample, edge cases, invalid ndim
    rect = np.linspace(0.0, 100.0, 120 * 240, dtype=np.float32).reshape(120, 240)
    rect_png = encode_grayscale_png(rect, target_size=64, preserve_aspect=True)
    rect_arr = _decode_grayscale_png(rect_png)
    assert rect_arr.shape == (32, 64)
    assert rect_arr.min() == 0 and rect_arr.max() == 255

    nan_arr = _decode_grayscale_png(encode_grayscale_png(np.full((8, 8), np.nan, dtype=np.float32)))
    assert nan_arr.shape == (8, 8) and np.all(nan_arr == 0)

    const_arr = _decode_grayscale_png(encode_grayscale_png(np.full((8, 8), 3.0, dtype=np.float32)))
    assert const_arr.shape == (8, 8) and np.all(const_arr == 128)

    with pytest.raises(ValueError, match="2D"):
        encode_grayscale_png(np.zeros((2, 4, 4), dtype=np.float32))

    # render_micrograph_png: aspect ratio, contrast stretch, LRU cache hit, missing file
    mic_path = tmp_path / "mic_rect.mrc"
    rng = np.random.default_rng(7)
    mic = rng.normal(0.0, 1.0, size=(256, 128)).astype(np.float32)
    write_mrc(mic_path, mic, voxel_size=1.0)
    mic_png_1 = render_micrograph_png(mic_path, target_size=64)
    mic_png_2 = render_micrograph_png(mic_path, target_size=64)
    assert mic_png_1 is mic_png_2
    mic_arr = _decode_grayscale_png(mic_png_1)
    assert mic_arr.shape == (64, 32)
    assert mic_arr.min() == 0 and mic_arr.max() == 255

    with pytest.raises(FileNotFoundError):
        render_micrograph_png(tmp_path / "missing.mrc")

    # render_fft_power_spectrum_png: DC spike suppressed, sinusoidal fringe peak visible
    fft_path = tmp_path / "mic_fringe.mrc"
    yy, xx = np.mgrid[:128, :128]
    fringe = (100.0 + 5.0 * np.cos(2.0 * np.pi * xx / 8.0)).astype(np.float32)
    write_mrc(fft_path, fringe, voxel_size=1.0)
    fft_png = render_fft_power_spectrum_png(fft_path, target_size=64)
    fft_arr = _decode_grayscale_png(fft_png)
    assert fft_arr.shape == (64, 64)
    # Peak at spatial frequency fx = 128/8 = 16 -> shifted index 64 +/- 16 -> downsampled 32 +/- 8
    assert fft_arr[32, 32] < 200
    assert max(int(fft_arr[32, 24]), int(fft_arr[32, 40])) >= 220

    with pytest.raises(FileNotFoundError):
        render_fft_power_spectrum_png(tmp_path / "missing.mrc")

    # read_pick_coords: MRC header dim inference, clamping, invalid row skip, fallback, missing file
    coords_path = tmp_path / "picks.star"
    block = StarBlock(
        name="particles",
        columns=["_rlnCoordinateX", "_rlnCoordinateY", "_rlnAutopickFigureOfMerit"],
        rows=[
            {"_rlnCoordinateX": 64.0, "_rlnCoordinateY": 128.0, "_rlnAutopickFigureOfMerit": 0.91234},
            {"_rlnCoordinateX": 200.0, "_rlnCoordinateY": -10.0, "_rlnAutopickFigureOfMerit": 0.5},
            {"_rlnCoordinateX": "bad", "_rlnCoordinateY": 10.0, "_rlnAutopickFigureOfMerit": 0.1},
        ],
    )
    write_star(coords_path, [block])
    res = read_pick_coords(coords_path, micrograph_path=mic_path)
    assert res["width"] == 128 and res["height"] == 256
    assert res["picks"] == [[0.5, 0.5, 0.9123], [1.0, 0.0, 0.5]]

    res_fb = read_pick_coords(coords_path)
    assert res_fb["width"] == 201 and res_fb["height"] == 129
    assert len(res_fb["picks"]) == 2

    res_missing = read_pick_coords(tmp_path / "no_picks.star", img_width=100, img_height=50)
    assert res_missing == {"width": 100, "height": 50, "picks": []}


def test_export_star_files_qc_optics_particles_and_classes(tmp_path: Path) -> None:
    """Exercise tt_cryo.live.export directly: QC filtering, optics, particles, corrupt STAR skip, and classes."""
    from tt_cryo.io.star import StarBlock, write_star
    from tt_cryo.live.export import export_star_files

    watch = tmp_path / "watch"
    out = tmp_path / "out"
    watch.mkdir()
    cfg = LiveConfig(
        watch_dir=watch,
        out_dir=out,
        pixel_size=0.83,
        voltage_kv=300.0,
        cs_mm=2.7,
        box_size=192,
        devices=[],
        backend="cpu",
    )
    store = LiveStateStore(out)
    try:
        # Movie 1: QC pass with full metadata and 2 picked particles
        coords_1 = tmp_path / "m1_picks.star"
        write_star(
            coords_1,
            [
                StarBlock(
                    name="particles",
                    columns=["_rlnCoordinateX", "_rlnCoordinateY", "_rlnAutopickFigureOfMerit"],
                    rows=[
                        {"_rlnCoordinateX": 12.5, "_rlnCoordinateY": 34.5, "_rlnAutopickFigureOfMerit": 0.85},
                        {"_rlnCoordinateX": 56.0, "_rlnCoordinateY": 78.0, "_rlnAutopickFigureOfMerit": 0.92},
                    ],
                )
            ],
        )
        store.register_movie("m1", watch / "m1.mrc", 100, 1.0)
        store.update_movie(
            "m1",
            status="done",
            micrograph_path=str(out / "m1_aligned.mrc"),
            coords_path=str(coords_1),
            defocus_u_a=12000.0,
            defocus_v_a=12500.0,
            defocus_angle_deg=15.0,
            ctf_max_res_a=3.4,
            ctf_fit_cc=0.91,
            total_motion_a=12.5,
            early_motion_a=8.0,
            late_motion_a=4.5,
            qc_pass=1,
            num_particles=2,
        )

        # Movie 2: QC rejected with 1 picked particle
        coords_2 = tmp_path / "m2_picks.star"
        write_star(
            coords_2,
            [
                StarBlock(
                    name="particles",
                    columns=["_rlnCoordinateX", "_rlnCoordinateY", "_rlnAutopickFigureOfMerit"],
                    rows=[
                        {"_rlnCoordinateX": 10.0, "_rlnCoordinateY": 20.0, "_rlnAutopickFigureOfMerit": 0.70},
                    ],
                )
            ],
        )
        store.register_movie("m2", watch / "m2.mrc", 100, 2.0)
        store.update_movie(
            "m2",
            status="done",
            micrograph_path=str(out / "m2_aligned.mrc"),
            coords_path=str(coords_2),
            defocus_u_a=18000.0,
            defocus_v_a=18200.0,
            defocus_angle_deg=45.0,
            ctf_max_res_a=9.5,
            qc_pass=0,
            num_particles=1,
        )

        # Movie 3: QC pass with missing optional metrics and unreadable coords file
        bad_coords = tmp_path / "m3_bad.star"
        bad_coords.write_text("not a valid star file\n")
        store.register_movie("m3", watch / "m3.mrc", 100, 3.0)
        store.update_movie(
            "m3",
            status="done",
            micrograph_path=str(out / "m3_aligned.mrc"),
            coords_path=str(bad_coords),
            qc_pass=1,
        )

        # Movie 4: queued (must never be exported)
        store.register_movie("m4", watch / "m4.mrc", 100, 4.0)

        store.record_class2d_round(
            round_num=2,
            status="done",
            mrcs_path="run_it025_classes.mrcs",
            num_classes=2,
            num_selected_classes=1,
            classes=[
                {"class_id": 1, "selected": True, "distribution": 0.65, "resolution_a": 5.2, "score": 0.88},
                {"class_id": 2, "selected": False, "distribution": 0.35, "resolution_a": 14.0, "score": 0.12},
            ],
            finished=True,
        )

        # Default: qc_only=True and custom export_dir
        custom_dir = tmp_path / "custom_export"
        res = export_star_files(store, cfg, export_dir=custom_dir)
        assert res["export_dir"] == str(custom_dir)
        assert res["num_micrographs"] == 2
        assert res["num_particles"] == 2
        assert res["num_selected_classes"] == 1
        assert res["class2d_round"] == 2

        mic_blocks = read_star(res["micrographs_ctf_star"])
        optics = mic_blocks["optics"].rows[0]
        assert float(optics["_rlnMicrographOriginalPixelSize"]) == pytest.approx(0.83)
        assert float(optics["_rlnMicrographPixelSize"]) == pytest.approx(0.83)
        assert float(optics["_rlnVoltage"]) == pytest.approx(300.0)
        assert float(optics["_rlnSphericalAberration"]) == pytest.approx(2.7)
        assert float(optics["_rlnAmplitudeContrast"]) == pytest.approx(0.1)
        assert int(optics["_rlnImageSize"]) == 192

        mic_rows = mic_blocks["micrographs"].rows
        assert [r["_rlnMicrographName"] for r in mic_rows] == [
            str(out / "m1_aligned.mrc"),
            str(out / "m3_aligned.mrc"),
        ]
        assert float(mic_rows[0]["_rlnDefocusU"]) == pytest.approx(12000.0)
        assert float(mic_rows[0]["_rlnDefocusV"]) == pytest.approx(12500.0)
        assert float(mic_rows[0]["_rlnCtfMaxResolution"]) == pytest.approx(3.4)
        assert float(mic_rows[0]["_rlnCtfFigureOfMerit"]) == pytest.approx(0.91)
        assert float(mic_rows[0]["_rlnAccumMotionTotal"]) == pytest.approx(12.5)
        assert float(mic_rows[0]["_rlnAccumMotionEarly"]) == pytest.approx(8.0)
        assert float(mic_rows[0]["_rlnAccumMotionLate"]) == pytest.approx(4.5)
        # Missing optional fields fall back to defaults
        assert float(mic_rows[1]["_rlnDefocusU"]) == pytest.approx(0.0)
        assert float(mic_rows[1]["_rlnCtfMaxResolution"]) == pytest.approx(99.0)

        part_rows = read_star(res["particles_star"])["particles"].rows
        assert len(part_rows) == 2
        assert float(part_rows[0]["_rlnCoordinateX"]) == pytest.approx(12.5)
        assert float(part_rows[0]["_rlnCoordinateY"]) == pytest.approx(34.5)
        assert float(part_rows[0]["_rlnAutopickFigureOfMerit"]) == pytest.approx(0.85)
        assert float(part_rows[0]["_rlnDefocusU"]) == pytest.approx(12000.0)
        assert float(part_rows[0]["_rlnDefocusV"]) == pytest.approx(12500.0)
        assert float(part_rows[0]["_rlnDefocusAngle"]) == pytest.approx(15.0)

        sel_rows = read_star(res["selected_classes_star"])["model_classes"].rows
        assert len(sel_rows) == 1
        assert sel_rows[0]["_rlnReferenceImage"] == "000001@run_it025_classes.mrcs"
        assert int(sel_rows[0]["_rlnClassNumber"]) == 1
        assert float(sel_rows[0]["_rlnClassDistribution"]) == pytest.approx(0.65)
        assert float(sel_rows[0]["_rlnEstimatedResolution"]) == pytest.approx(5.2)
        assert float(sel_rows[0]["_rlnClassScore"]) == pytest.approx(0.88)

        # include_rejected=True writes to config.out_dir / "exports" and includes m2
        res_all = export_star_files(store, cfg, include_rejected=True)
        assert res_all["export_dir"] == str(out / "exports")
        assert res_all["num_micrographs"] == 3
        assert res_all["num_particles"] == 3
    finally:
        store.close()

