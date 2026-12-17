"""Host-side and optional Blackhole device tests for RELION-5 Blush 3D U-Net."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tt_cryo import cli
from tt_cryo.io.mrc import read_mrc, write_mrc
from tt_cryo.refine.blush_kernels import ensure_stage23_kernels
from tt_cryo.refine.blush import (
    BLUSH_BLOCK_SIZE,
    BlushDenoiser,
    BlushUNetTorch,
    _trilinear_1d_matrix,
    align_channels,
    compute_fsc,
    get_local_std,
    get_radial_mask,
    make_weight_box,
    pad_volume_for_blocks,
    scanning_block_coords,
    slice_volume_from_pad,
)


def test_align_channels_multiple_of_32():
    assert align_channels(1) == 32
    assert align_channels(2) == 32
    assert align_channels(16) == 32
    assert align_channels(32) == 32
    assert align_channels(33) == 64
    assert align_channels(256) == 256
    assert align_channels(512) == 512


@pytest.mark.parametrize("length", [2, 4, 8, 16, 32])
def test_trilinear_1d_matrix_matches_pytorch(length: int):
    torch.manual_seed(0)
    x = torch.randn(1, 3, length, length, length)
    ref = F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=True)

    m = _trilinear_1d_matrix(length)
    # Apply separable M along D, H, W
    h = torch.einsum("od,bchw->bcohw", m, x.permute(0, 1, 2, 3, 4)) if False else None
    # Direct matmul matching BlushUNetTTNN
    s = length
    c = 3
    xc = x.permute(0, 2, 3, 4, 1).contiguous()  # (1, s, s, s, c)
    yd = (m @ xc.reshape(s, s * s * c)).reshape(2 * s, s, s * c)
    yh = torch.matmul(m, yd).reshape(4 * s * s, s, c)
    yw = torch.matmul(m, yh).reshape(1, 2 * s, 2 * s, 2 * s, c).permute(0, 4, 1, 2, 3)

    assert torch.allclose(yw, ref, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("shape", [(48, 48, 48), (64, 64, 64), (70, 75, 81), (96, 96, 96), (100, 100, 100)])
def test_pad_and_slice_non_32_aligned_boxes(shape: tuple[int, int, int]):
    rng = np.random.default_rng(123)
    vol = torch.from_numpy(rng.standard_normal(shape).astype(np.float32))
    mask = torch.ones_like(vol)
    padded, padded_mask, offset, orig = pad_volume_for_blocks(vol, BLUSH_BLOCK_SIZE, strides=20, input_mask=mask)
    assert orig == shape
    assert all(d >= BLUSH_BLOCK_SIZE for d in padded.shape)
    assert padded_mask is not None
    recovered = slice_volume_from_pad(padded, offset, orig)
    assert tuple(recovered.shape) == shape
    assert torch.equal(recovered, vol)


def test_scanning_block_coords_covers_entire_volume():
    for shape in [(64, 64, 64), (100, 100, 100), (128, 128, 128), (150, 130, 110)]:
        coords = scanning_block_coords(shape, block_size=64, strides=32)
        covered = np.zeros(shape, dtype=np.int32)
        for z, y, x in coords:
            covered[z : z + 64, y : y + 64, x : x + 64] += 1
        assert int(covered.min()) >= 1


def test_weight_box_and_local_std():
    w = make_weight_box(64, margin=10)
    assert w.shape == (64, 64, 64)
    assert np.isfinite(w).all()
    assert w.min() >= np.float32(1e-6)
    assert w[32, 32, 32] > w[10, 10, 10]

    g = torch.randn(32, 32, 32)
    s = get_local_std(g, size=4)
    assert s.shape == (32, 32, 32)
    assert torch.isfinite(s).all()
    assert float(s.min()) >= 0.0


def test_fsc_identical_and_noisy():
    rng = np.random.default_rng(7)
    vol = rng.standard_normal((48, 48, 48)).astype(np.float32)
    same = compute_fsc(vol, vol, voxel_size=1.5)
    assert same["min_fsc"] > 0.99999
    assert same["mean_fsc"] > 0.99999

    noisy = vol + 0.01 * rng.standard_normal((48, 48, 48)).astype(np.float32)
    near = compute_fsc(vol, noisy, voxel_size=1.5)
    assert near["min_fsc"] > 0.99


def test_blush_torch_denoiser_non_32_aligned_roundtrip(tmp_path: Path):
    torch.manual_seed(0)
    model = BlushUNetTorch().eval()
    sd = model.state_dict()
    assert len(sd) == 90

    # Non-32-aligned 70x70x70 volume exercises padding, overlap-add, and exact slicing back
    rng = np.random.default_rng(42)
    vol = rng.standard_normal((70, 70, 70)).astype(np.float32)
    in_mrc = tmp_path / "half1_70.mrc"
    out_mrc = tmp_path / "half1_70_blush.mrc"
    write_mrc(in_mrc, vol, voxel_size=1.5)

    with BlushDenoiser(backend="torch", state_dict=sd, strides=32) as denoiser:
        stats = denoiser.denoise_mrc(in_mrc, out_mrc, strides=32, sample_aiclk=False)

    assert out_mrc.is_file()
    out_vol, hdr = read_mrc(out_mrc)
    assert out_vol.shape == (70, 70, 70)
    assert np.isfinite(out_vol).all()
    assert abs(hdr.voxel_size[0] - 1.5) < 1e-4
    assert stats["blocks_run"] >= 1


def test_blush_cli_dry_run_flags(capsys):
    for argv in [
        ["blush", "--i", "half1.mrc", "--o", "half1_blush.mrc", "--dry-run", "--json"],
        ["blush", "--in-map", "half1.mrc", "--out-map", "half1_blush.mrc", "--backend", "ttnn", "--dry-run", "--json"],
        ["blush", "run_it005_half1_class001_external_reconstruct.star", "--dry-run", "--json"],
    ]:
        rc = cli.main(argv)
        out = capsys.readouterr().out
        data = json.loads(out)
        assert rc == 0
        assert data["status"] == "dry-run"
        assert data["stage"] == "blush"


@pytest.mark.skipif(
    os.environ.get("TT_RUN_DEVICE_TESTS") != "1",
    reason="Set TT_RUN_DEVICE_TESTS=1 with TT_VISIBLE_DEVICES=<card> to run Blackhole Blush parity test.",
)
def test_blush_ttnn_device_block_parity():
    from tt_cryo.refine.blush import BlushUNetTTNN
    from tt_cryo.primitives.device import aiclk, open_device

    chip = int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])
    torch.manual_seed(0)
    pt_model = BlushUNetTorch().eval()
    grid = torch.randn(1, 64, 64, 64, dtype=torch.float32)
    local_std = torch.rand(1, 64, 64, 64, dtype=torch.float32) + 0.5

    with torch.no_grad():
        pt_out, pt_mask = pt_model(grid, local_std)

    dev = open_device(chip, l1_small_size=65536)
    import ttnn
    try:
        tt_model = BlushUNetTTNN(pt_model.state_dict(), device=dev)
        assert not tt_model._multi_cq, "Expected graceful 1-CQ fallback on externally opened 1-CQ device"
        tt_out, tt_mask = tt_model.forward_block(grid, local_std)
        clk = aiclk(chip)
        tt_model.close()
    finally:
        ttnn.close_device(dev)

    pcc_out = torch.corrcoef(torch.stack([pt_out.flatten(), tt_out.flatten()]))[0, 1].item()
    pcc_mask = torch.corrcoef(torch.stack([pt_mask.flatten(), tt_mask.flatten()]))[0, 1].item()
    assert pcc_out >= 0.9995, f"Blush ttnn output PCC {pcc_out:.6f} < 0.9995 (aiclk={clk} MHz)"
    assert pcc_mask >= 0.995, f"Blush ttnn mask PCC {pcc_mask:.6f} < 0.995 (aiclk={clk} MHz)"


@pytest.mark.skipif(
    os.environ.get("TT_RUN_DEVICE_TESTS") != "1",
    reason="Set TT_RUN_DEVICE_TESTS=1 with TT_VISIBLE_DEVICES=<card> to run Blackhole Blush 2-CQ test.",
)
def test_blush_ttnn_device_2cq_default_and_1cq_fallback():
    from tt_cryo.primitives.device import open_device

    chip = int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])
    torch.manual_seed(1)
    pt_model = BlushUNetTorch().eval()
    sd = pt_model.state_dict()
    vol = np.random.default_rng(7).standard_normal((96, 96, 96)).astype(np.float32)

    with BlushDenoiser(backend="torch", state_dict=sd, strides=32) as pt_den:
        ref = pt_den.denoise_volume(vol, strides=32, sample_aiclk=False)[0]

    # Default 2-CQ path (owns device; respects explicit TT_CRYO_NUM_CQS=1 override)
    expect_multi_cq = int(os.environ.get("TT_CRYO_NUM_CQS", "2")) >= 2
    with BlushDenoiser(backend="ttnn", state_dict=sd, chip=chip, strides=32) as tt_den:
        assert tt_den._model is not None and tt_den._model._multi_cq == expect_multi_cq
        out_2cq = tt_den.denoise_volume(vol, strides=32, sample_aiclk=False)[0]
    assert np.isfinite(out_2cq).all()
    pcc_2cq = float(np.corrcoef(ref.ravel(), out_2cq.ravel())[0, 1])
    assert pcc_2cq >= 0.999, f"Blush 2-CQ volume PCC {pcc_2cq:.6f} < 0.999"

    # Graceful 1-CQ fallback on externally opened 1-CQ device
    import ttnn
    dev = open_device(chip, l1_small_size=65536)
    try:
        with BlushDenoiser(backend="ttnn", state_dict=sd, device=dev, strides=32) as tt_1cq:
            assert tt_1cq._model is not None and not tt_1cq._model._multi_cq
            out_1cq = tt_1cq.denoise_volume(vol, strides=32, sample_aiclk=False)[0]
    finally:
        ttnn.close_device(dev)
    assert np.isfinite(out_1cq).all()
    pcc_1cq = float(np.corrcoef(ref.ravel(), out_1cq.ravel())[0, 1])
    assert pcc_1cq >= 0.999, f"Blush 1-CQ fallback volume PCC {pcc_1cq:.6f} < 0.999"


_STAGE234_KERNEL_KEYS = {
    "im2col",
    "inorm_small_rm",
    "inorm_small_tile",
    "dsa_stats_bat",
    "dsa_stats_p16_bat",
    "stats_fin_bat",
    "aff_silu_bat",
    "dsa_s64_p16",
    "sfin_s64_p16",
    "aff_s64_p16_sh",
    "inc1_aff_skip_p16",
    "mp3d_s64_p16",
    "up_add_s64_p16",
    "up4_epilogue_outc",
}


def test_blush_kernels_materialize():
    """Verify ensure_stage23_kernels() writes all 14 content-addressed TT-Metal kernel triplets."""
    import hashlib

    paths = ensure_stage23_kernels()
    assert set(paths.keys()) == _STAGE234_KERNEL_KEYS
    for key, triplet in paths.items():
        assert len(triplet) == 3, f"{key}: expected (reader, compute, writer) paths"
        for p_str in triplet:
            p = Path(p_str)
            assert p.is_file(), f"{key}: missing kernel file {p}"
            src = p.read_text()
            assert "kernel_main" in src, f"{key}: {p.name} missing kernel_main"
            digest = hashlib.sha256(src.encode()).hexdigest()[:16]
            assert p.stem.endswith(f"_{digest}"), f"{key}: filename {p.name} hash mismatch ({digest})"


@pytest.mark.skipif(
    os.environ.get("TT_RUN_DEVICE_TESTS") != "1",
    reason="Set TT_RUN_DEVICE_TESTS=1 with --chip N or TT_VISIBLE_DEVICES=N to run Blackhole Blush kernels parity test.",
)
def test_blush_kernels_stage234_device_parity(request: pytest.FixtureRequest):
    """Exercise all Stage 2/3/4 blush_kernels.py custom TT-Metal kernels on Blackhole (b=2, s=64) vs fp32."""
    from tt_cryo.refine.blush import BlushUNetTTNN
    from tt_cryo.primitives.device import aiclk, open_device

    opt_chip = request.config.getoption("--chip", default=None)
    chip = int(opt_chip) if opt_chip is not None else int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])
    expected_paths = ensure_stage23_kernels()
    assert set(expected_paths.keys()) == _STAGE234_KERNEL_KEYS

    torch.manual_seed(2)
    pt_model = BlushUNetTorch().eval()
    grid = torch.randn(2, 64, 64, 64, dtype=torch.float32)
    local_std = torch.rand(2, 64, 64, 64, dtype=torch.float32) + 0.5

    with torch.no_grad():
        pt_out, pt_mask = pt_model(grid, local_std)

    dev = open_device(chip, l1_small_size=65536)
    import ttnn
    try:
        tt_model = BlushUNetTTNN(pt_model.state_dict(), device=dev)
        assert tt_model._s23_paths == expected_paths, "BlushUNetTTNN did not load ensure_stage23_kernels() paths"
        assert tt_model._s64_sh_info is not None, "Stage 4 s=64 sharded packed-16 kernels not active on device"
        tt_out, tt_mask = tt_model.forward_block(grid, local_std)
        clk = aiclk(chip)
        tt_model.close()
    finally:
        ttnn.close_device(dev)

    assert torch.isfinite(tt_out).all() and torch.isfinite(tt_mask).all()
    for bi in range(2):
        pcc_out = torch.corrcoef(torch.stack([pt_out[bi].flatten(), tt_out[bi].flatten()]))[0, 1].item()
        pcc_mask = torch.corrcoef(torch.stack([pt_mask[bi].flatten(), tt_mask[bi].flatten()]))[0, 1].item()
        assert pcc_out >= 0.9995, f"Blush kernels block {bi} output PCC {pcc_out:.6f} < 0.9995 (aiclk={clk} MHz)"
        assert pcc_mask >= 0.995, f"Blush kernels block {bi} mask PCC {pcc_mask:.6f} < 0.995 (aiclk={clk} MHz)"
