"""Unit tests for pure-Python/NumPy STAR and MRC2014 I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tt_microscopy.io import StarBlock, read_mrc, read_star, write_mrc, write_star


def test_star_roundtrip_multi_block_and_quotes(tmp_path: Path):
    optics = StarBlock(
        name="optics",
        columns=["_rlnOpticsGroupName", "_rlnOpticsGroup", "_rlnImagePixelSize", "_rlnVoltage"],
        rows=[
            {
                "_rlnOpticsGroupName": "optics group 1",
                "_rlnOpticsGroup": 1,
                "_rlnImagePixelSize": 1.34,
                "_rlnVoltage": 300.0,
            }
        ],
    )
    particles = StarBlock(
        name="particles",
        columns=["_rlnImageName", "_rlnCoordinateX", "_rlnCoordinateY", "_rlnOpticsGroup"],
        rows=[
            {"_rlnImageName": "000001@Extract/job001/a.mrcs", "_rlnCoordinateX": 120.5, "_rlnCoordinateY": 240.25, "_rlnOpticsGroup": 1},
            {"_rlnImageName": "000002@Extract/job001/a.mrcs", "_rlnCoordinateX": 512.0, "_rlnCoordinateY": 64.0, "_rlnOpticsGroup": 1},
        ],
    )
    meta = StarBlock(name="general", values={"_rlnFinalResolution": 3.24, "_rlnComment": "half map"})

    star_path = tmp_path / "particles.star"
    write_star(star_path, [meta, optics, particles])
    parsed = read_star(star_path)

    assert list(parsed.keys()) == ["general", "optics", "particles"]
    assert parsed["general"].values["_rlnFinalResolution"] == pytest.approx(3.24)
    assert parsed["general"].values["_rlnComment"] == "half map"
    assert len(parsed["optics"]) == 1
    assert parsed["optics"].rows[0]["_rlnOpticsGroupName"] == "optics group 1"
    assert parsed["optics"].rows[0]["_rlnImagePixelSize"] == pytest.approx(1.34)
    assert len(parsed["particles"]) == 2
    assert parsed["particles"].rows[1]["_rlnCoordinateX"] == pytest.approx(512.0)


def test_star_reads_comments_and_relion3_format(tmp_path: Path):
    p = tmp_path / "legacy.star"
    p.write_text(
        "# RELION 3 style\n"
        "data_\n"
        "loop_\n"
        "_rlnCoordinateX #1\n"
        "_rlnCoordinateY #2\n"
        "10.5 20.5 # inline comment\n"
        "30 40\n",
        encoding="utf-8",
    )
    blocks = read_star(p)
    assert "" in blocks
    assert blocks[""].rows == [
        {"_rlnCoordinateX": 10.5, "_rlnCoordinateY": 20.5},
        {"_rlnCoordinateX": 30, "_rlnCoordinateY": 40},
    ]


@pytest.mark.parametrize("dtype,mode", [(np.float32, 2), (np.int16, 1), (np.float16, 12)])
def test_mrc_roundtrip_2d_and_3d(tmp_path: Path, dtype, mode):
    rng = np.random.default_rng(42)
    img2d = (rng.normal(size=(32, 48)) * 10).astype(dtype)
    p2 = tmp_path / f"img_{mode}.mrc"
    write_mrc(p2, img2d, voxel_size=1.34, origin=(1.0, 2.0, 0.0))
    got2, hdr2 = read_mrc(p2)
    assert hdr2.nx == 48 and hdr2.ny == 32 and hdr2.nz == 1 and hdr2.mode == mode
    assert hdr2.voxel_size == pytest.approx((1.34, 1.34, 1.34), rel=1e-5)
    assert hdr2.origin == pytest.approx((1.0, 2.0, 0.0), rel=1e-5)
    np.testing.assert_array_equal(got2, img2d)

    vol3d = (rng.normal(size=(8, 12, 16)) * 5).astype(dtype)
    p3 = tmp_path / f"vol_{mode}.mrc"
    write_mrc(p3, vol3d, voxel_size=(1.1, 1.2, 1.3))
    got3, hdr3 = read_mrc(p3)
    assert hdr3.nx == 16 and hdr3.ny == 12 and hdr3.nz == 8 and hdr3.mode == mode
    assert hdr3.voxel_size == pytest.approx((1.1, 1.2, 1.3), rel=1e-5)
    np.testing.assert_array_equal(got3, vol3d)
