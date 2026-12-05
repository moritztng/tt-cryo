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

from tt_microscopy import cli
from tt_microscopy.io.mrc import read_mrc, write_mrc
from tt_microscopy.refine.blush import (
    BLUSH_BLOCK_SIZE,
    CHANNEL_ALIGN,
    BlushDenoiser,
    BlushUNetTTNN,
    BlushUNetTorch,
    _group_norm_dram_grid,
    _group_norm_num_out_blocks,
    _group_norm_virtual_cols,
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
    assert w.min() >= 1e-6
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


@pytest.mark.parametrize("grid", [(11, 10), (13, 10), (10, 10), (8, 8)])
def test_group_norm_dram_grid_and_blocks_all_blush_layers(grid: tuple[int, int]):
    max_x, max_y = grid
    # All non-bottleneck Blush layers (s = 64, 32, 16, 8, 4)
    for s, out_pad in [(64, 32), (32, 32), (16, 64), (8, 128), (4, 256)]:
        nvox = s * s * s
        ht = nvox // CHANNEL_ALIGN
        dims = _group_norm_dram_grid(max_x, max_y, out_pad, out_pad, nvox)
        assert dims is not None, f"Expected valid DRAM grid for s={s}, C={out_pad}, grid={grid}"
        gx, gy = dims
        assert 1 <= gx <= max_x and 1 <= gy <= max_y
        nvc = _group_norm_virtual_cols(gx, out_pad, out_pad)
        assert nvc > 0
        assert out_pad % nvc == 0
        assert (out_pad // nvc) % CHANNEL_ALIGN == 0
        num_virtual_rows = (gx // nvc) * gy
        assert num_virtual_rows <= ht
        assert ht % num_virtual_rows == 0
        per_core_mt = ht // num_virtual_rows
        nb = _group_norm_num_out_blocks(per_core_mt)
        assert 1 <= nb <= per_core_mt
        assert per_core_mt % nb == 0
        assert per_core_mt // nb <= 64

    # Bottleneck (s=2 -> nvox=8, not divisible by 32) must fall back to masked reduction
    assert _group_norm_dram_grid(max_x, max_y, 256, 256, 8) is None


@pytest.mark.parametrize("s,out_ch", [(8, 16), (4, 64)])
def test_fused_group_norm_matches_instancenorm3d_with_padded_channels(s: int, out_ch: int):
    torch.manual_seed(17 + s)
    out_pad = align_channels(out_ch)
    x = torch.randn(1, out_ch, s, s, s, dtype=torch.float32) * 2.5 + 0.7
    norm = torch.nn.InstanceNorm3d(out_ch, affine=True, eps=1e-5).eval()
    with torch.no_grad():
        norm.weight.copy_(torch.randn(out_ch) * 0.5 + 1.0)
        norm.bias.copy_(torch.randn(out_ch) * 0.3)
        ref = F.silu(norm(x))

        x_pad = F.pad(x, (0, 0, 0, 0, 0, 0, 0, out_pad - out_ch))
        g_pad = F.pad(norm.weight, (0, out_pad - out_ch))
        b_pad = F.pad(norm.bias, (0, out_pad - out_ch))

        out_f32 = F.silu(F.group_norm(x_pad, num_groups=out_pad, weight=g_pad, bias=b_pad, eps=1e-5))
        assert torch.allclose(out_f32[:, :out_ch], ref, atol=1e-5, rtol=1e-4)
        if out_pad > out_ch:
            assert torch.equal(out_f32[:, out_ch:], torch.zeros_like(out_f32[:, out_ch:]))

        # bf16 check mirrors Blackhole dataflow
        out_bf16 = F.silu(
            F.group_norm(
                x_pad.to(torch.bfloat16),
                num_groups=out_pad,
                weight=g_pad.to(torch.bfloat16),
                bias=b_pad.to(torch.bfloat16),
                eps=1e-5,
            )
        ).float()
        pcc = torch.corrcoef(torch.stack([ref.flatten(), out_bf16[:, :out_ch].flatten()]))[0, 1].item()
        assert pcc >= 0.9999, f"bf16 group_norm+silu PCC {pcc:.6f} < 0.9999"
        if out_pad > out_ch:
            assert torch.equal(out_bf16[:, out_ch:], torch.zeros_like(out_bf16[:, out_ch:]))


def test_blush_ttnn_fused_instancenorm_dispatch_and_parity_host(monkeypatch):
    """Verify fused group_norm dispatch, zero layout conversions, bottleneck fallback, and numerical parity."""
    from types import SimpleNamespace

    class _FakeTensor:
        def __init__(self, data: torch.Tensor, layout: str):
            self.data = data
            self.layout = layout

    class _FakeCoreGrid:
        def __init__(self, y: int, x: int):
            self.x = int(x)
            self.y = int(y)

    class _FakeDevice:
        def compute_with_storage_grid_size(self):
            return _FakeCoreGrid(y=10, x=11)

        def arch(self):
            return "blackhole"

    op_log: list[tuple[str, str]] = []

    def _from_torch(t: torch.Tensor, dtype=None, layout="ROW_MAJOR", device=None):
        return _FakeTensor(t.clone().float(), layout)

    def _to_layout(t: _FakeTensor, layout: str):
        op_log.append(("to_layout", f"{t.layout}->{layout}"))
        return _FakeTensor(t.data.clone(), layout)

    def _reshape(t: _FakeTensor, shape):
        return _FakeTensor(t.data.reshape(shape), t.layout)

    def _group_norm(
        x: _FakeTensor,
        *,
        num_groups: int,
        epsilon: float = 1e-12,
        input_mask=None,
        weight=None,
        bias=None,
        core_grid=None,
        inplace: bool = True,
        output_layout=None,
        num_out_blocks: int = 1,
        compute_kernel_config=None,
    ):
        assert x.layout == "ROW_MAJOR"
        assert output_layout == "ROW_MAJOR"
        assert inplace is False
        assert input_mask is not None and core_grid is not None
        assert num_out_blocks >= 1
        op_log.append(("group_norm", f"G={num_groups},nb={num_out_blocks}"))
        # x is (1, 1, nvox, C) -> (1, C, nvox)
        xc = x.data.squeeze(0).squeeze(0).transpose(0, 1).unsqueeze(0)
        g = weight.data.flatten()[:num_groups]
        b = bias.data.flatten()[:num_groups]
        y = F.group_norm(xc, num_groups=num_groups, weight=g, bias=b, eps=epsilon)
        y = y.squeeze(0).transpose(0, 1).reshape(x.data.shape)
        return _FakeTensor(y, output_layout)

    def _silu(x: _FakeTensor):
        op_log.append(("silu", x.layout))
        return _FakeTensor(F.silu(x.data), x.layout)

    def _conv3d(input_tensor, weight_tensor, bias_tensor, **kwargs):
        # Input (1, D, H, W, Cin_pad) -> (1, Cin_pad, D, H, W)
        x = input_tensor.data.permute(0, 4, 1, 2, 3)
        w = weight_tensor.data
        b = bias_tensor.data.reshape(-1)
        y = F.conv3d(x, w, b, stride=1, padding=1)
        return _FakeTensor(y.permute(0, 2, 3, 4, 1).contiguous(), "ROW_MAJOR")

    fake_ttnn = SimpleNamespace(
        bfloat16="bfloat16",
        TILE_LAYOUT="TILE",
        ROW_MAJOR_LAYOUT="ROW_MAJOR",
        MathFidelity=SimpleNamespace(HiFi4="HiFi4"),
        CoreGrid=_FakeCoreGrid,
        Conv3dConfig=lambda **kw: kw,
        init_device_compute_kernel_config=lambda *a, **kw: "ckc",
        from_torch=_from_torch,
        to_device=lambda t, dev: t,
        to_layout=_to_layout,
        reshape=_reshape,
        deallocate=lambda t: None,
        group_norm=_group_norm,
        silu=_silu,
        mean=lambda x, dim, keepdim=True, **kw: _FakeTensor(x.data.mean(dim=dim, keepdim=keepdim), x.layout),
        sum=lambda x, dim, keepdim=True, **kw: _FakeTensor(x.data.sum(dim=dim, keepdim=keepdim), x.layout),
        subtract=lambda a, b: _FakeTensor(a.data - (b.data if isinstance(b, _FakeTensor) else b), a.layout),
        add=lambda a, b: _FakeTensor(a.data + (b.data if isinstance(b, _FakeTensor) else b), a.layout),
        multiply=lambda a, b: _FakeTensor(a.data * (b.data if isinstance(b, _FakeTensor) else b), a.layout),
        square=lambda a: _FakeTensor(a.data * a.data, a.layout),
        rsqrt=lambda a: _FakeTensor(torch.rsqrt(a.data), a.layout),
        create_group_norm_weight_bias_rm=lambda t, c, nvc: t.reshape(1, 1, c // 32, 32),
        create_group_norm_input_mask=lambda c, g, nvc, dt: _FakeTensor(torch.ones(1, g, 32, 32), "TILE"),
        experimental=SimpleNamespace(
            prepare_conv3d_weights=lambda weight_tensor, **kw: weight_tensor,
            conv3d=_conv3d,
        ),
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)

    torch.manual_seed(0)
    # depth=2, block_size=8 gives spatial sizes 8 (nvox=512, fused), 4 (nvox=64, fused), 2 (nvox=8, fallback)
    pt = BlushUNetTorch(depth=2, width=16).eval()
    sd = pt.state_dict()
    dev = _FakeDevice()

    fused = BlushUNetTTNN(sd, device=dev, block_size=8, depth=2, width=16, fused_norm=True)
    unfused = BlushUNetTTNN(sd, device=dev, block_size=8, depth=2, width=16, fused_norm=False)

    # Check layer wiring: s=8 and s=4 use fused group_norm; bottleneck s=2 uses masked fallback
    assert fused.inc[0].gn_grid is not None
    assert fused.down[0][0].gn_grid is not None
    assert fused.down[1][0].gn_grid is None  # s=2, nvox=8 % 32 != 0
    assert fused.down[1][1].gn_grid is None
    # Mask cache reuses masks across layers with the same (out_pad, nvc)
    assert fused.inc[0].gn_mask is fused.inc[1].gn_mask

    # Run inc double_conv (s=8, in=2->16->16, padded to 32) and verify zero to_layout + exact parity
    x_pt = torch.randn(1, 2, 8, 8, 8)
    with torch.no_grad():
        ref_inc = pt.inc(x_pt)

    x_pad = F.pad(x_pt.permute(0, 2, 3, 4, 1), (0, CHANNEL_ALIGN - 2))
    op_log.clear()
    out_fused = fused._run_double_conv(_FakeTensor(x_pad, "ROW_MAJOR"), fused.inc)
    fused_ops = list(op_log)
    assert sum(1 for name, _ in fused_ops if name == "group_norm") == 2
    assert sum(1 for name, _ in fused_ops if name == "to_layout") == 0
    assert [arg for name, arg in fused_ops if name == "silu"] == ["ROW_MAJOR", "ROW_MAJOR"]

    op_log.clear()
    out_unfused = unfused._run_double_conv(_FakeTensor(x_pad, "ROW_MAJOR"), unfused.inc)
    unfused_ops = list(op_log)
    assert sum(1 for name, _ in unfused_ops if name == "group_norm") == 0
    assert sum(1 for name, _ in unfused_ops if name == "to_layout") == 4

    got_fused = out_fused.data[:, :, :, :, :16].permute(0, 4, 1, 2, 3)
    got_unfused = out_unfused.data[:, :, :, :, :16].permute(0, 4, 1, 2, 3)
    assert torch.allclose(got_fused, ref_inc, atol=1e-5, rtol=1e-4)
    assert torch.allclose(got_fused, got_unfused, atol=1e-5, rtol=1e-4)
    assert torch.equal(out_fused.data[:, :, :, :, 16:], torch.zeros_like(out_fused.data[:, :, :, :, 16:]))

    # Run bottleneck (s=2, nvox=8) and verify masked fallback matches PyTorch
    x_bot = torch.randn(1, 32, 2, 2, 2)
    with torch.no_grad():
        ref_bot = pt.down[1](x_bot)
    op_log.clear()
    out_bot = fused._run_double_conv(_FakeTensor(x_bot.permute(0, 2, 3, 4, 1).contiguous(), "ROW_MAJOR"), fused.down[1])
    assert sum(1 for name, _ in op_log if name == "group_norm") == 0
    got_bot = out_bot.data.permute(0, 4, 1, 2, 3)
    assert torch.allclose(got_bot, ref_bot, atol=1e-5, rtol=1e-4)

    fused.close()
    unfused.close()


def test_blush_ttnn_device_block_parity(chip: int):
    from tt_microscopy.primitives.device import aiclk, open_device

    torch.manual_seed(0)
    pt_model = BlushUNetTorch().eval()
    grid = torch.randn(1, 64, 64, 64, dtype=torch.float32)
    local_std = torch.rand(1, 64, 64, 64, dtype=torch.float32) + 0.5

    with torch.no_grad():
        pt_out, pt_mask = pt_model(grid, local_std)

    dev = open_device(chip)
    import ttnn
    try:
        tt_fused = BlushUNetTTNN(pt_model.state_dict(), device=dev, fused_norm=True)
        tt_out, tt_mask = tt_fused.forward_block(grid, local_std)
        clk = aiclk(chip)
        tt_fused.close()

        tt_unfused = BlushUNetTTNN(pt_model.state_dict(), device=dev, fused_norm=False)
        unfused_out, unfused_mask = tt_unfused.forward_block(grid, local_std)
        tt_unfused.close()
    finally:
        ttnn.close_device(dev)

    pcc_out = torch.corrcoef(torch.stack([pt_out.flatten(), tt_out.flatten()]))[0, 1].item()
    pcc_mask = torch.corrcoef(torch.stack([pt_mask.flatten(), tt_mask.flatten()]))[0, 1].item()
    pcc_ab = torch.corrcoef(torch.stack([unfused_out.flatten(), tt_out.flatten()]))[0, 1].item()
    pcc_ab_mask = torch.corrcoef(torch.stack([unfused_mask.flatten(), tt_mask.flatten()]))[0, 1].item()
    assert pcc_out >= 0.999, f"Blush ttnn fused output PCC {pcc_out:.6f} < 0.999 (aiclk={clk} MHz)"
    assert pcc_mask >= 0.999, f"Blush ttnn fused mask PCC {pcc_mask:.6f} < 0.999 (aiclk={clk} MHz)"
    assert pcc_ab >= 0.9995, f"Blush fused vs unfused output PCC {pcc_ab:.6f} < 0.9995 (aiclk={clk} MHz)"
    assert pcc_ab_mask >= 0.9995, f"Blush fused vs unfused mask PCC {pcc_ab_mask:.6f} < 0.9995 (aiclk={clk} MHz)"
