"""Tests for Gate G3 Human UX: live QC curation API, micrograph/FFT rendering, and CLI preflight ergonomics."""

from __future__ import annotations

import json
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from tt_microscopy import cli as cli_mod
from tt_microscopy.ax import EXIT_PREFLIGHT, EXIT_USAGE
from tt_microscopy.cli import main as cli_main
from tt_microscopy.io.mrc import write_mrc
from tt_microscopy.io.star import StarBlock, write_star
from tt_microscopy.live import (
    LiveConfig,
    LiveDashboardServer,
    LiveSession,
    LiveStateStore,
    QCCriteria,
    read_pick_coords,
    render_fft_power_spectrum_png,
    render_micrograph_png,
)


def _http_json(url: str, *, method: str = "GET", payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_bytes(url: str) -> tuple[int, str, bytes]:
    with urllib.request.urlopen(url, timeout=10.0) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read()


# ---- 1. SQLite Migration, Non-Destructive QC Curation, and Overrides ----


def test_sqlite_idempotent_qc_override_migration(tmp_path: Path) -> None:
    """Pre-existing live_state.sqlite3 DBs without qc_override migrate cleanly on open."""
    db_path = tmp_path / "live_state.sqlite3"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE movies (
            movie_id TEXT PRIMARY KEY,
            path TEXT NOT NULL,
            size_bytes INTEGER NOT NULL DEFAULT 0,
            mtime REAL NOT NULL DEFAULT 0.0,
            discovered_at REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'queued',
            micrograph_path TEXT,
            denoised_path TEXT,
            coords_path TEXT,
            total_motion_a REAL,
            early_motion_a REAL,
            late_motion_a REAL,
            drift_trajectory_json TEXT,
            defocus_u_a REAL,
            defocus_v_a REAL,
            defocus_angle_deg REAL,
            astigmatism_a REAL,
            ctf_max_res_a REAL,
            ctf_fit_cc REAL,
            ice_score REAL,
            qc_pass INTEGER,
            qc_reasons_json TEXT,
            num_particles INTEGER NOT NULL DEFAULT 0,
            pick_round INTEGER NOT NULL DEFAULT 1,
            elapsed_motioncorr_s REAL,
            elapsed_ctf_s REAL,
            elapsed_pick_s REAL,
            error TEXT,
            updated_at REAL NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO movies(movie_id, path, discovered_at, status, ctf_max_res_a, qc_pass, updated_at) "
        "VALUES ('m0.eer', '/tmp/m0.eer', 1.0, 'done', 3.4, 1, 1.0)"
    )
    conn.commit()
    conn.close()

    store = LiveStateStore(tmp_path)
    try:
        m = store.get_movie("m0.eer")
        assert m is not None
        assert m["qc_override"] is None
        updated = store.set_movie_override("m0.eer", "reject")
        assert updated is not None
        assert updated["qc_override"] == "reject"
        assert updated["qc_pass"] is False
    finally:
        store.close()


def test_unbounded_thresholds_and_manual_overrides(tmp_path: Path) -> None:
    """Setting max_ctf_res_a with min_ctf_res_a=None never auto-pins a lower bound."""
    store = LiveStateStore(tmp_path)
    try:
        for mid, ctf, mot in [
            ("good_2p4.eer", 2.4, 18.0),
            ("ok_3p8.eer", 3.8, 25.0),
            ("bad_7p5.eer", 7.5, 40.0),
            ("outlier_mot.eer", 3.5, 1900.0),
        ]:
            store.register_movie(mid, tmp_path / mid, 1000, time.time())
            store.update_movie(
                mid,
                status="done",
                ctf_max_res_a=ctf,
                total_motion_a=mot,
                defocus_u_a=12000.0,
                defocus_v_a=12200.0,
                astigmatism_a=200.0,
                ice_score=0.9,
            )

        crit = QCCriteria(max_ctf_res_a=4.0, min_ctf_res_a=None, max_total_motion_a=150.0)
        counts = store.reevaluate_qc(crit)
        assert counts == {"kept": 2, "rejected": 2, "total": 4}
        assert store.get_movie("good_2p4.eer")["qc_pass"] is True
        bad = store.get_movie("bad_7p5.eer")
        assert bad["qc_pass"] is False
        assert any("ctf_fit" in r for r in bad["qc_reasons"])

        # Force-keep bad_7p5.eer and verify reevaluate_qc respects the manual override
        store.set_movie_override("bad_7p5.eer", "keep", criteria=crit)
        counts2 = store.reevaluate_qc(crit)
        assert counts2 == {"kept": 3, "rejected": 1, "total": 4}
        assert store.get_movie("bad_7p5.eer")["qc_pass"] is True

        # Clearing max_total_motion_a to None admits the 1900 A motion exposure without pinning min
        crit.update_from_dict({"max_total_motion_a": None})
        assert crit.max_total_motion_a is None
        assert crit.min_total_motion_a is None
        counts3 = store.reevaluate_qc(crit)
        assert counts3 == {"kept": 4, "rejected": 0, "total": 4}
    finally:
        store.close()


# ---- 2. Pure-NumPy Micrograph / 2D FFT Renderer & Pick Coords ----


def test_render_micrograph_fft_and_pick_coords(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    img = rng.normal(0.0, 1.0, size=(256, 256)).astype(np.float32)
    mic = tmp_path / "mic01.mrc"
    write_mrc(mic, img, voxel_size=1.0)

    raw_png = render_micrograph_png(mic, target_size=128)
    assert raw_png.startswith(b"\x89PNG\r\n\x1a\n")
    # Second call hits LRU cache and returns identical bytes
    assert render_micrograph_png(mic, target_size=128) == raw_png

    fft_png = render_fft_power_spectrum_png(mic, target_size=128)
    assert fft_png.startswith(b"\x89PNG\r\n\x1a\n")

    coords_star = tmp_path / "mic01_topaz.star"
    write_star(
        coords_star,
        [
            StarBlock(
                name="",
                columns=["_rlnCoordinateX", "_rlnCoordinateY", "_rlnAutopickFigureOfMerit"],
                rows=[
                    {"_rlnCoordinateX": 64.0, "_rlnCoordinateY": 128.0, "_rlnAutopickFigureOfMerit": 3.5},
                    {"_rlnCoordinateX": 192.0, "_rlnCoordinateY": 32.0, "_rlnAutopickFigureOfMerit": 2.1},
                ],
            )
        ],
    )
    res = read_pick_coords(coords_star, micrograph_path=mic)
    assert res["width"] == 256
    assert res["height"] == 256
    assert len(res["picks"]) == 2
    assert res["picks"][0][0] == pytest.approx(0.25, abs=1e-4)
    assert res["picks"][0][1] == pytest.approx(0.50, abs=1e-4)


# ---- 3. Live Dashboard HTTP Endpoints ----


def test_live_server_g3_endpoints(tmp_path: Path) -> None:
    watch = tmp_path / "watch"
    out = tmp_path / "out"
    watch.mkdir()
    out.mkdir()

    cfg = LiveConfig(watch_dir=watch, out_dir=out, devices=[], backend="cpu", denoise=True)
    session = LiveSession(cfg)

    rng = np.random.default_rng(11)
    mic1 = out / "m1.mrc"
    den1 = out / "m1_den.mrc"
    crd1 = out / "m1_topaz.star"
    write_mrc(mic1, rng.normal(size=(128, 128)).astype(np.float32), voxel_size=1.0)
    write_mrc(den1, rng.normal(size=(128, 128)).astype(np.float32), voxel_size=1.0)
    write_star(
        crd1,
        [
            StarBlock(
                name="",
                columns=["_rlnCoordinateX", "_rlnCoordinateY", "_rlnAutopickFigureOfMerit"],
                rows=[{"_rlnCoordinateX": 32.0, "_rlnCoordinateY": 64.0, "_rlnAutopickFigureOfMerit": 4.2}],
            )
        ],
    )

    session.store.register_movie("m1.eer", watch / "m1.eer", 1000, time.time() - 10)
    session.store.update_movie(
        "m1.eer",
        status="done",
        micrograph_path=str(mic1),
        denoised_path=str(den1),
        coords_path=str(crd1),
        ctf_max_res_a=3.2,
        total_motion_a=20.0,
        defocus_u_a=12000.0,
        defocus_v_a=12200.0,
        astigmatism_a=200.0,
        ice_score=0.9,
        num_particles=1,
        qc_pass=True,
        qc_reasons=[],
    )
    session.store.register_movie("m2.eer", watch / "m2.eer", 1000, time.time() - 5)
    session.store.update_movie(
        "m2.eer",
        status="done",
        micrograph_path=str(mic1),
        ctf_max_res_a=9.8,
        total_motion_a=25.0,
        defocus_u_a=14000.0,
        defocus_v_a=14200.0,
        astigmatism_a=200.0,
        ice_score=1.0,
        num_particles=0,
        qc_pass=False,
        qc_reasons=["ctf_fit 9.80 A > 8.00 A"],
    )

    mrcs_p = out / "classes.mrcs"
    write_mrc(mrcs_p, rng.normal(size=(3, 32, 32)).astype(np.float32), voxel_size=1.0)
    session.store.record_class2d_round(
        1,
        status="done",
        mrcs_path=str(mrcs_p),
        num_classes=3,
        num_selected_classes=2,
        num_selected_particles=300,
        mean_selected_score=0.75,
        classes=[
            {"class_id": 1, "score": 0.90, "particle_count": 200, "distribution": 0.5, "resolution_a": 4.0, "selected": True},
            {"class_id": 2, "score": 0.60, "particle_count": 100, "distribution": 0.25, "resolution_a": 6.0, "selected": True},
            {"class_id": 3, "score": 0.20, "particle_count": 100, "distribution": 0.25, "resolution_a": 14.0, "selected": False},
        ],
        finished=True,
    )

    server = LiveDashboardServer(session, host="127.0.0.1", port=0)
    url = server.start()
    try:
        # Dashboard HTML loads with zero em dashes
        st, ct, html_bytes = _http_bytes(f"{url}/")
        assert st == 200
        assert "text/html" in ct
        html = html_bytes.decode("utf-8")
        assert "\u2014" not in html
        assert "Exposure QC &amp; Curation" in html
        assert "Micrograph Inspector" in html

        # GET /api/exposures filtering
        all_exp = _http_json(f"{url}/api/exposures?status=all")
        assert all_exp["total"] == 2
        kept_exp = _http_json(f"{url}/api/exposures?status=kept")
        assert kept_exp["total"] == 1
        assert kept_exp["exposures"][0]["movie_id"] == "m1.eer"
        assert kept_exp["exposures"][0]["has_raw"] is True
        assert kept_exp["exposures"][0]["has_denoised"] is True
        assert kept_exp["exposures"][0]["has_picks"] is True

        # GET /api/exposures/<id>/image (raw, denoised, fft)
        for mode in ("raw", "denoised", "fft"):
            st, ct, png = _http_bytes(f"{url}/api/exposures/m1.eer/image?mode={mode}")
            assert st == 200
            assert ct == "image/png"
            assert png.startswith(b"\x89PNG\r\n\x1a\n")

        # GET /api/exposures/<id>/picks
        picks = _http_json(f"{url}/api/exposures/m1.eer/picks")
        assert picks["movie_id"] == "m1.eer"
        assert len(picks["picks"]) == 1

        # POST /api/qc-thresholds with null (unbounded)
        thr_res = _http_json(
            f"{url}/api/qc-thresholds",
            method="POST",
            payload={"max_ctf_res_a": 12.0, "min_ctf_res_a": None},
        )
        assert thr_res["ok"] is True
        assert thr_res["kept"] == 2
        assert thr_res["qc_criteria"]["min_ctf_res_a"] is None

        # POST /api/exposures/<id>/override
        ov_res = _http_json(
            f"{url}/api/exposures/m2.eer/override",
            method="POST",
            payload={"override": "reject"},
        )
        assert ov_res["ok"] is True
        assert ov_res["movie"]["qc_pass"] is False
        assert ov_res["counts"]["kept"] == 1

        # POST /api/classes/select by min_score and by selected_ids
        sel1 = _http_json(f"{url}/api/classes/select", method="POST", payload={"min_score": 0.8})
        assert sel1["ok"] is True
        assert sel1["gallery"]["num_selected_classes"] == 1

        sel2 = _http_json(f"{url}/api/classes/select", method="POST", payload={"selected_ids": [1, 3]})
        assert sel2["ok"] is True
        assert sel2["gallery"]["num_selected_classes"] == 2

        # Preserved G4 AX endpoints
        verdict = _http_json(f"{url}/api/qc-verdict")
        assert "qc_verdict" in verdict
        cls_no_img = _http_json(f"{url}/api/classes?include_images=0")
        assert all("image_data_url" not in c for c in cls_no_img["classes"])
    finally:
        server.stop()
        session.stop()


# ---- 4. CLI & Onboarding Ergonomics ----


def test_conda_mpirun_mismatch_detected_in_doctor_and_relion_stage(monkeypatch, capsys, tmp_path: Path) -> None:
    fake_relion = tmp_path / "relion_refine_mpi"
    fake_relion.write_bytes(b"\x7fELF" + b"\x00" * 16)
    fake_relion.chmod(0o755)
    conda_mpirun = "/opt/miniconda3/envs/bio/bin/mpirun"

    monkeypatch.setattr(cli_mod, "_linked_mpi_library", lambda _p: "/usr/lib/x86_64-linux-gnu/libmpi.so.40")
    orig_which = cli_mod.shutil.which
    monkeypatch.setattr(
        cli_mod.shutil,
        "which",
        lambda cmd: conda_mpirun if cmd == "mpirun" else orig_which(cmd),
    )

    # 1. doctor surfaces mpi_consistency warning with exact fix
    rc_doc = cli_main(["doctor", "--relion-bin", str(fake_relion), "--json"])
    out_doc = json.loads(capsys.readouterr().out)
    assert rc_doc == 0
    by_name = {c["name"]: c for c in out_doc["checks"]}
    assert "mpi_consistency" in by_name
    assert by_name["mpi_consistency"]["status"] == "warn"
    assert "--mpirun /usr/bin/mpirun" in by_name["mpi_consistency"]["fix"]

    # 2. refine fails fast with EXIT_PREFLIGHT before spawning MPI
    monkeypatch.setattr(Path, "is_file", lambda self: str(self) in (str(fake_relion), conda_mpirun))
    rc_ref = cli_main(
        [
            "refine",
            "--relion-bin",
            str(fake_relion),
            "--mpirun",
            conda_mpirun,
            "--ranks",
            "3",
            "--json",
            "--",
            "--i",
            "nonexistent_stub.star",
            "--o",
            "Refine3D/run",
        ]
    )
    out_ref = json.loads(capsys.readouterr().out)
    assert rc_ref == EXIT_PREFLIGHT
    assert "mpirun" in out_ref["error"].lower()
    assert "--mpirun /usr/bin/mpirun" in out_ref["error"]


def test_star_preflight_validation_catches_missing_columns(capsys, tmp_path: Path) -> None:
    bad_particles = tmp_path / "bad_particles.star"
    write_star(
        bad_particles,
        {
            "particles": StarBlock(
                name="particles",
                columns=["_rlnCoordinateX", "_rlnCoordinateY"],
                rows=[{"_rlnCoordinateX": 10.0, "_rlnCoordinateY": 20.0}],
            )
        },
    )
    stub = tmp_path / "stub_relion.sh"
    stub.write_text("#!/bin/sh\nexit 0\n")
    stub.chmod(0o755)

    rc = cli_main(
        [
            "classify2d",
            "--relion-bin",
            str(stub),
            "--json",
            "--",
            "--i",
            str(bad_particles),
            "--o",
            str(tmp_path / "out" / "run"),
        ]
    )
    data = json.loads(capsys.readouterr().out)
    assert rc == EXIT_USAGE
    assert "_rlnImageName" in data["error"]
    assert "extract" in data["error"]

    # Bad STAR for rank
    bad_rank = tmp_path / "bad_rank.star"
    write_star(
        bad_rank,
        {"micrographs": StarBlock(name="micrographs", columns=["_rlnMicrographName"], rows=[{"_rlnMicrographName": "a.mrc"}])},
    )
    rc2 = cli_main(["rank", "--i", str(bad_rank), "--o", str(tmp_path / "rank_out"), "--json"])
    data2 = json.loads(capsys.readouterr().out)
    assert rc2 == EXIT_USAGE
    assert "model_classes" in data2["error"]
    assert "classify2d" in data2["error"]


def test_smart_preset_autoselection_and_explicit_override(monkeypatch, capsys) -> None:
    # 32 chips -> galaxy
    monkeypatch.setattr(cli_mod, "scan_devices", lambda: [{"index": i, "aiclk_mhz": 1350} for i in range(32)])
    assert cli_mod._detect_default_preset() == "galaxy"
    rc = cli_main(["classify2d", "--dry-run", "--json", "--", "--i", "p.star", "--o", "out/run"])
    d_glx = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert d_glx["preset"] == "galaxy"

    # Explicit --preset workstation overrides 32-chip auto-detection
    rc_exp = cli_main(["classify2d", "--preset", "workstation", "--dry-run", "--json", "--", "--i", "p.star", "--o", "out/run"])
    d_exp = json.loads(capsys.readouterr().out)
    assert rc_exp == 0
    assert d_exp["preset"] == "workstation"

    # 4 chips -> workstation
    monkeypatch.setattr(cli_mod, "scan_devices", lambda: [{"index": i, "aiclk_mhz": 1350} for i in range(4)])
    assert cli_mod._detect_default_preset() == "workstation"

    # 0 chips -> cpu
    monkeypatch.setattr(cli_mod, "scan_devices", lambda: [])
    assert cli_mod._detect_default_preset() == "cpu"


def test_doctor_aiclk_guard_warns_below_1200_mhz(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli_mod, "scan_devices", lambda: [{"index": 0, "aiclk_mhz": 800}])
    rc = cli_main(["doctor", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0
    by_name = {c["name"]: c for c in data["checks"]}
    assert "aiclk_guard" in by_name
    assert by_name["aiclk_guard"]["status"] == "warn"
    assert "800 MHz" in by_name["aiclk_guard"]["detail"]
