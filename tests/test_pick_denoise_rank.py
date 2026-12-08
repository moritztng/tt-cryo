"""Unit and optional Blackhole device parity tests for Topaz, Topaz-Denoise, and ClassRanker."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tt_cryo.cli import main as cli_main
from tt_cryo.io.mrc import write_mrc
from tt_cryo.io.star import StarBlock, read_star, write_star
from tt_cryo.pick._common import (
    BATCH_PAD_MULTIPLE,
    compute_pcc,
    fold_stride2_conv_weights_2x2,
    pad_batch_array,
    space_to_depth_2x2,
)
from tt_cryo.pick.class_ranker import (
    ClassRankerNet,
    rank_classes,
    score_classes_torch,
)
from tt_cryo.pick.denoise import (
    UDenoiseNet,
    UDenoiseNetSmall,
    compute_psnr_ssim,
    denoise_micrograph,
)
from tt_cryo.pick.topaz import (
    RESNET8_PAD,
    TopazResNet8,
    downsample_micrograph,
    nms_2d,
    normalize_micrograph,
    pick_micrographs,
)


def test_space_to_depth_stride2_algebraic_equivalence():
    """2x2 space-to-depth + folded 4x4 stride-1 conv is bit-equivalent to 7x7 stride-2 conv."""
    torch.manual_seed(42)
    x = torch.randn(2, 1, 64, 64)
    w = torch.randn(16, 1, 7, 7)
    b = torch.randn(16)

    ref = F.conv2d(x, w, b, stride=2)
    s2d = torch.from_numpy(space_to_depth_2x2(x.numpy()))
    wf = fold_stride2_conv_weights_2x2(w)
    got = F.conv2d(s2d, wf, b, stride=1)

    assert got.shape == ref.shape
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_topaz_polyphase_exact_equivalence():
    """4x4 polyphase decomposition of strided ResNet8 matches dense model.fill() exactly."""
    torch.manual_seed(7)
    net = TopazResNet8(units=8).eval()
    x = torch.randn(1, 1, 32, 32)
    with torch.no_grad():
        ref = net.forward_dense(x)
        x_pad = F.pad(x, (RESNET8_PAD, RESNET8_PAD, RESNET8_PAD, RESNET8_PAD))
        poly = torch.zeros_like(ref)
        for dy in range(4):
            for dx in range(4):
                sub = x_pad[:, :, dy : dy + 32 + 2 * RESNET8_PAD - 3, dx : dx + 32 + 2 * RESNET8_PAD - 3]
                poly[:, :, dy::4, dx::4] = net.forward_strided(sub)
    assert ref.shape == (1, 1, 32, 32)
    assert float((ref - poly).abs().max()) < 5e-5


def test_downsample_and_normalize_micrograph():
    rng = np.random.default_rng(0)
    raw = rng.normal(loc=5.0, scale=2.0, size=(512, 480)).astype(np.float16)
    down = downsample_micrograph(raw, scale=4)
    assert down.shape == (128, 120)
    assert down.dtype == np.float32
    norm = normalize_micrograph(down)
    assert abs(float(norm.mean())) < 5e-5
    assert abs(float(norm.std()) - 1.0) < 1e-4


def test_nms_2d_suppression_and_ordering():
    sm = np.full((64, 64), -10.0, dtype=np.float32)
    sm[20, 30] = 5.0
    sm[22, 31] = 4.0  # within radius 5 of (30, 20) -> suppressed
    sm[50, 10] = 3.5  # outside radius 5 -> kept
    xy, scores = nms_2d(sm, radius=5, threshold=0.0)
    assert xy.shape == (2, 2)
    assert np.allclose(xy[0], [30.0, 20.0])
    assert np.allclose(xy[1], [10.0, 50.0])
    assert scores[0] == pytest.approx(5.0)
    assert scores[1] == pytest.approx(3.5)


def test_denoise_tiled_overlap_add_non32_sizes():
    """Tiled overlap-add handles arbitrary non-32-aligned micrographs without seam or shape errors."""
    torch.manual_seed(1)
    net = UDenoiseNetSmall(nf=4, width=5, top_width=3).eval()
    rng = np.random.default_rng(3)
    img = rng.normal(loc=10.0, scale=3.0, size=(173, 197)).astype(np.float32)

    out = denoise_micrograph(img, net, patch_size=64, padding=32)
    assert out.shape == img.shape
    assert out.dtype == np.float32
    assert np.isfinite(out).all()

    with pytest.raises(ValueError, match="multiple of 32"):
        denoise_micrograph(img, net, patch_size=50, padding=32)


def test_pad_batch_multiple_32():
    arr = np.ones((36, 4), dtype=np.float32)
    padded, orig_n = pad_batch_array(arr, BATCH_PAD_MULTIPLE)
    assert orig_n == 36
    assert padded.shape == (64, 4)
    assert np.all(padded[:36] == 1.0)
    assert np.all(padded[36:] == 0.0)


def test_class_ranker_star_io_end_to_end(tmp_path: Path):
    """ClassRanker reads model.star + classes.mrcs + data.star and writes ranked/selected STARs."""
    # Save synthetic weights for deterministic offline host test
    torch.manual_seed(0)
    net = ClassRankerNet().eval()
    # Bias final layer so all classes score > 0.6 -> all active classes selected at min_score=0.5
    with torch.no_grad():
        net.classifier_images_and_features[4].weight.zero_()
        net.classifier_images_and_features[4].bias.fill_(0.75)
    ckpt_path = tmp_path / "ranker.ckpt"
    torch.save({"model_state_dict": net.state_dict()}, ckpt_path)

    # Create 4 classes (class 3 empty), 48x48 stack (tests resize to 64x64)
    stack = np.random.default_rng(0).normal(size=(4, 48, 48)).astype(np.float32)
    mrcs_path = tmp_path / "run_it025_classes.mrcs"
    write_mrc(mrcs_path, stack)

    mc_rows = [
        {
            "_rlnReferenceImage": f"{i + 1:06d}@{mrcs_path.name}",
            "_rlnClassDistribution": 0.0 if i == 2 else 0.33,
            "_rlnAccuracyRotations": 3.5,
            "_rlnAccuracyTranslationsAngst": 2.5,
            "_rlnEstimatedResolution": 15.0,
            "_rlnOverallFourierCompleteness": 1.0,
        }
        for i in range(4)
    ]
    model_star = write_star(
        tmp_path / "run_it025_model.star",
        {"model_classes": StarBlock(name="model_classes", columns=list(mc_rows[0].keys()), rows=mc_rows)},
    )
    part_rows = [{"_rlnImageName": f"{i+1:06d}@p.mrcs", "_rlnClassNumber": (i % 4) + 1} for i in range(12)]
    write_star(
        tmp_path / "run_it025_data.star",
        {"particles": StarBlock(name="particles", columns=["_rlnImageName", "_rlnClassNumber"], rows=part_rows)},
    )

    out_dir = tmp_path / "rank_out"
    res = rank_classes(
        model_star,
        out_dir,
        min_score=0.5,
        backend="torch",
        weights_path=ckpt_path,
    )
    assert res.num_classes == 4
    assert res.num_scored == 3
    assert res.selected_classes == [1, 2, 4]
    assert res.num_selected_particles == 9
    assert Path(res.rank_model_star).is_file()
    assert Path(res.class_averages_star).is_file()
    assert Path(res.particles_star).is_file()
    out_parts = read_star(res.particles_star)["particles"]
    assert len(out_parts.rows) == 9
    assert all(int(r["_rlnClassNumber"]) in {1, 2, 4} for r in out_parts.rows)


def test_topaz_pick_star_output_torch(tmp_path: Path):
    """pick_micrographs writes standard RELION coordinate STAR files on host torch backend."""
    torch.manual_seed(0)
    net = TopazResNet8(units=32).eval()
    sd = {
        "features.features.0.conv.weight": net.conv0.weight.detach(),
        "features.features.0.conv.bias": net.conv0.bias.detach(),
        "features.features.1.conv0.weight": net.res1_conv0.weight.detach(),
        "features.features.1.conv0.bias": net.res1_conv0.bias.detach(),
        "features.features.1.conv1.weight": net.res1_conv1.weight.detach(),
        "features.features.1.conv1.bias": net.res1_conv1.bias.detach(),
        "features.features.2.proj.weight": net.res2_proj.weight.detach(),
        "features.features.2.conv0.weight": net.res2_conv0.weight.detach(),
        "features.features.2.conv0.bias": net.res2_conv0.bias.detach(),
        "features.features.2.conv1.weight": net.res2_conv1.weight.detach(),
        "features.features.2.conv1.bias": net.res2_conv1.bias.detach(),
        "features.features.3.conv0.weight": net.res3_conv0.weight.detach(),
        "features.features.3.conv0.bias": net.res3_conv0.bias.detach(),
        "features.features.3.conv1.weight": net.res3_conv1.weight.detach(),
        "features.features.3.conv1.bias": net.res3_conv1.bias.detach(),
        "features.features.4.conv.weight": net.conv4.weight.detach(),
        "features.features.4.conv.bias": net.conv4.bias.detach(),
        "classifier.weight": net.classifier.weight.detach(),
        "classifier.bias": torch.tensor([2.0]),
    }
    wpath = tmp_path / "resnet8_u32.sav"
    torch.save(sd, wpath)

    mic_dir = tmp_path / "mics"
    write_mrc(mic_dir / "mic_001.mrc", np.random.default_rng(1).normal(size=(256, 256)).astype(np.float32))
    out_dir = tmp_path / "picks"
    res = pick_micrographs(
        mic_dir,
        out_dir,
        scale=2,
        threshold=-100.0,
        radius=8,
        model_name="resnet8_u32",
        mode="strided",
        backend="torch",
        weights_path=wpath,
    )
    assert res.num_micrographs == 1
    assert res.total_particles > 0
    star_path = Path(res.coord_files[0])
    assert star_path.is_file()
    blk = next(iter(read_star(star_path).values()))
    assert blk.columns == ["_rlnCoordinateX", "_rlnCoordinateY", "_rlnAutopickFigureOfMerit"]
    assert len(blk.rows) == res.total_particles


def test_cli_pick_denoise_rank_dry_run_json(capsys):
    cases = [
        ["pick", "--micrographs", "mics/", "--out", "out/", "--backend", "ttnn", "--scale", "4", "--threshold", "0.0", "--radius", "8", "--dry-run", "--json"],
        ["denoise", "--micrographs", "mics/", "--out", "out/", "--backend", "ttnn", "--patch-size", "512", "--dry-run", "--json"],
        ["rank", "--optimiser", "run_it025_optimiser.star", "--out", "out/", "--min-score", "0.5", "--backend", "ttnn", "--dry-run", "--json"],
    ]
    for argv in cases:
        rc = cli_main(argv)
        data = json.loads(capsys.readouterr().out)
        assert rc == 0
        assert data["status"] == "dry-run"
        assert data["backend_available"] is True


def test_denoise_pool2x_rejects_mixed_batch_sizes(monkeypatch):
    """TTNNTopazDenoiser._pool2x must reject mixing batch sizes (max_pool2d cache collision)."""
    import sys
    import types
    from tt_cryo.pick.denoise import TTNNTopazDenoiser

    fake_ttnn = types.SimpleNamespace(
        ROW_MAJOR_LAYOUT="RM",
        DRAM_MEMORY_CONFIG="DRAM",
        to_layout=lambda x, layout: x,
        reshape=lambda x, shape: x,
        max_pool2d=lambda **kw: kw["input_tensor"],
        to_memory_config=lambda x, cfg: x,
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)

    eng = TTNNTopazDenoiser.__new__(TTNNTopazDenoiser)
    eng._pool_batch_size = None
    assert eng._pool2x("x", 1, 64, 64, 48)[1:] == (32, 32)
    assert eng._pool2x("x", 1, 32, 32, 48)[1:] == (16, 16)
    with pytest.raises(ValueError, match="constant batch size B"):
        eng._pool2x("x", 2, 64, 64, 48)



@pytest.mark.skipif(
    os.environ.get("TT_CRYO_DEVICE_TESTS") != "1",
    reason="Set TT_CRYO_DEVICE_TESTS=1 with TT_VISIBLE_DEVICES=<card> to run Blackhole device parity tests",
)
def test_blackhole_device_parity_all_three():
    """End-to-end Blackhole ttnn parity gate for Topaz, Topaz-Denoise, and ClassRanker."""
    import ttnn
    from tt_cryo.pick._common import DEFAULT_L1_SMALL_SIZE
    from tt_cryo.pick.class_ranker import TTNNClassRanker, load_torch_class_ranker
    from tt_cryo.pick.denoise import TTNNTopazDenoiser, load_torch_denoiser
    from tt_cryo.pick.topaz import TTNNTopazPicker, load_torch_topaz
    from tt_cryo.primitives.device import open_device

    chip = int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])
    rng = np.random.default_rng(123)
    dev = open_device(chip, l1_small_size=DEFAULT_L1_SMALL_SIZE)
    try:
        # 1. ClassRanker parity (PCC >= 0.995, non-32 N=36 AND multi-chunk N=256)
        cr_model = load_torch_class_ranker()
        cr_eng = TTNNClassRanker(dev)
        imgs = rng.normal(size=(36, 64, 64)).astype(np.float32)
        feats = rng.normal(size=(36, 24)).astype(np.float32)
        cr_pt = score_classes_torch(imgs, feats, model=cr_model)
        cr_tt = cr_eng.score_batch(imgs, feats)
        assert compute_pcc(cr_tt, cr_pt) >= 0.995

        imgs_big = rng.normal(size=(256, 64, 64)).astype(np.float32)
        feats_big = rng.normal(size=(256, 24)).astype(np.float32)
        cr_pt_big = score_classes_torch(imgs_big, feats_big, model=cr_model)
        cr_tt_big = cr_eng.score_batch(imgs_big, feats_big)
        assert cr_tt_big.shape == (256,)
        assert compute_pcc(cr_tt_big, cr_pt_big) >= 0.995
        cr_eng.release_traces()

        # 2. Topaz ResNet8 parity (single + per-batch-index verification on 4 distinct micrographs)
        top_model = load_torch_topaz("resnet8_u64")
        top_eng = TTNNTopazPicker(dev, model_name="resnet8_u64")
        mics = [rng.normal(size=(256, 256)).astype(np.float32) for _ in range(4)]
        with torch.no_grad():
            top_pts = [top_model(torch.from_numpy(m)[None, None], mode="strided")[0, 0].numpy() for m in mics]
        top_tts = top_eng.score_batch(mics, mode="strided")
        assert len(top_tts) == 4
        for idx in range(4):
            assert compute_pcc(top_tts[idx], top_pts[idx]) >= 0.99
        top_eng.release_traces()

        # 3. Topaz-Denoise parity (PCC >= 0.995, non-32 size 293x311)
        crop = rng.normal(size=(293, 311)).astype(np.float32)
        den_pt = denoise_micrograph(crop, load_torch_denoiser("unet-small"), patch_size=256, padding=64)
        den_tt = denoise_micrograph(crop, TTNNTopazDenoiser(dev, model_name="unet-small"), patch_size=256, padding=64)
        assert compute_pcc(den_tt, den_pt) >= 0.995
    finally:
        from tt_cryo.pick._common import clear_multi_cq_cache
        clear_multi_cq_cache(dev)
        ttnn.close_device(dev)


def test_denoise_polyphase_folds_exact_vs_pytorch() -> None:
    """Verify 2x2 polyphase folds for Topaz-Denoise enc1+pool1 and dec1 match PyTorch fp32 everywhere."""
    import torch
    import torch.nn.functional as F
    from tt_cryo.pick.denoise import (
        fold_conv5x5_polyphase2x2,
        fold_enc1_11x11_polyphase2x2,
        fold_upsample2x_conv5x5,
    )

    torch.manual_seed(42)

    # 1. upsample2x + conv5x5 -> conv3x3 at half resolution
    h_in = torch.randn(1, 6, 12, 14)
    w5 = torch.randn(5, 6, 5, 5)
    b5 = torch.randn(5)
    y_ref_up = F.conv2d(F.interpolate(h_in, scale_factor=2, mode="nearest"), w5, b5, padding=2)
    w3_up, b3_up = fold_upsample2x_conv5x5(w5, b5)
    y_f_up = F.conv2d(h_in, w3_up, b3_up, padding=1)
    y_f_up = y_f_up.reshape(1, 2, 2, 5, 12, 14).permute(0, 3, 4, 1, 5, 2).reshape(1, 5, 24, 28)
    assert (y_ref_up - y_f_up).abs().max().item() < 5e-5

    # 2. conv5x5 -> 2x2 polyphase conv3x3 at half resolution
    x_in = torch.randn(1, 3, 24, 28)
    w5p = torch.randn(4, 3, 5, 5)
    b5p = torch.randn(4)
    y_ref_p = F.conv2d(x_in, w5p, b5p, padding=2)
    x_s2d = x_in.reshape(1, 3, 12, 2, 14, 2).permute(0, 3, 5, 1, 2, 4).reshape(1, 12, 12, 14)
    w3p, b3p = fold_conv5x5_polyphase2x2(w5p, b5p)
    y_f_p = F.conv2d(x_s2d, w3p, b3p, padding=1)
    y_f_p = y_f_p.reshape(1, 2, 2, 4, 12, 14).permute(0, 3, 4, 1, 5, 2).reshape(1, 4, 24, 28)
    assert (y_ref_p - y_f_p).abs().max().item() < 5e-5

    # 3. enc1 (11x11) + leaky_relu + max_pool2d(2x2) -> 4x asymmetric-padded 6x6 + max
    x1 = torch.randn(1, 1, 32, 32)
    w11 = torch.randn(8, 1, 11, 11)
    b11 = torch.randn(8)
    y_ref_e1 = F.max_pool2d(F.leaky_relu(F.conv2d(x1, w11, b11, padding=5), 0.1), 2)
    x1_s2d = x1.reshape(1, 1, 16, 2, 16, 2).permute(0, 3, 5, 1, 2, 4).reshape(1, 4, 16, 16)
    ys = []
    for w6, b6, (pt, pb, pl, pr) in fold_enc1_11x11_polyphase2x2(w11, b11):
        xp = F.pad(x1_s2d, (pl, pr, pt, pb))
        ys.append(F.leaky_relu(F.conv2d(xp, w6, b6, padding=0), 0.1))
    y_f_e1 = torch.maximum(torch.maximum(ys[0], ys[1]), torch.maximum(ys[2], ys[3]))
    assert (y_ref_e1 - y_f_e1).abs().max().item() < 5e-5


def test_class_ranker_polyphase_folds_exact_vs_pytorch() -> None:
    """Verify 2x2 polyphase folds for ClassRanker Conv3x3 s=1/s=2 match PyTorch fp32."""
    import torch
    import torch.nn.functional as F
    from tt_cryo.pick.class_ranker import (
        fold_conv3x3_s1_p1_poly2x2,
        fold_conv3x3_s2_p1_poly2x2,
    )

    torch.manual_seed(7)
    x = torch.randn(2, 3, 16, 16)
    x_s2d = x.reshape(2, 3, 8, 2, 8, 2).permute(0, 3, 5, 1, 2, 4).reshape(2, 12, 8, 8)

    w1 = torch.randn(5, 3, 3, 3)
    b1 = torch.randn(5)
    y1_ref = F.conv2d(x, w1, b1, stride=1, padding=1)
    wf1, bf1 = fold_conv3x3_s1_p1_poly2x2(w1, b1)
    y1_f = F.conv2d(x_s2d, wf1, bf1, stride=1, padding=1)
    y1_f = y1_f.reshape(2, 2, 2, 5, 8, 8).permute(0, 3, 4, 1, 5, 2).reshape(2, 5, 16, 16)
    assert (y1_ref - y1_f).abs().max().item() < 5e-5

    w2 = torch.randn(6, 3, 3, 3)
    b2 = torch.randn(6)
    y2_ref = F.conv2d(x, w2, b2, stride=2, padding=1)
    wf2, bf2 = fold_conv3x3_s2_p1_poly2x2(w2, b2)
    y2_f = F.conv2d(F.pad(x_s2d, (1, 0, 1, 0)), wf2, bf2, stride=1, padding=0)
    assert (y2_ref - y2_f).abs().max().item() < 5e-5


def test_topaz_numpy_bf16_s2d_bit_exact() -> None:
    """Verify pure-NumPy RNE fp32->bf16 + 2x2 s2d prep matches PyTorch bit-for-bit."""
    import torch
    from tt_cryo.pick.topaz import RESNET8_PAD, TTNNTopazPicker

    rng = np.random.default_rng(13)
    vals = rng.normal(size=(64, 64)).astype(np.float32)
    # Include exact ties-to-even edge cases (odd and even mantissa LSB)
    vals[0, 0] = np.float32(1.0 + 2.0**-8)
    vals[0, 1] = np.float32(1.0 + 3.0 * 2.0**-8)
    vals[0, 2] = np.float32(-0.0)
    u16 = TTNNTopazPicker._fp32_to_bf16_u16(vals)
    pt_u16 = torch.from_numpy(vals).to(torch.bfloat16).view(torch.uint16).numpy()
    assert np.array_equal(u16, pt_u16)

    chunk = rng.normal(size=(3, 1, 96, 128)).astype(np.float32)
    got_s2d, b, hs, ws, exp_h, exp_w = TTNNTopazPicker._prep_nchw_chunk(chunk)
    assert (b, hs, ws, exp_h, exp_w) == (3, 48, 64, 7, 15)
    ref_s2d = (
        torch.from_numpy(chunk)
        .to(torch.bfloat16)
        .reshape(3, 1, 48, 2, 64, 2)
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(3, 48, 64, 4)
        .contiguous()
    )
    assert torch.equal(got_s2d.reshape(3, 48, 64, 4), ref_s2d)

    img = rng.normal(size=(32, 48)).astype(np.float32)
    h4, w4 = 32, 48
    hs_d = (h4 + 2 * RESNET8_PAD) // 2
    ws_d = (w4 + 2 * RESNET8_PAD) // 2
    got_phases = TTNNTopazPicker._prep_dense_outer_bf16(img, h4, w4, hs_d, ws_d)
    assert len(got_phases) == 4
    padded = np.pad(img, ((RESNET8_PAD, RESNET8_PAD + 2), (RESNET8_PAD, RESNET8_PAD + 2)), mode="constant")
    for idx, (dy0, dx0) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        sub = padded[dy0 : dy0 + 2 * hs_d, dx0 : dx0 + 2 * ws_d]
        ref_p = (
            torch.from_numpy(sub)
            .to(torch.bfloat16)
            .reshape(1, hs_d, 2, ws_d, 2)
            .permute(0, 1, 3, 2, 4)
            .reshape(1, hs_d, ws_d, 4)
            .contiguous()
        )
        assert torch.equal(got_phases[idx].reshape(1, hs_d, ws_d, 4), ref_p)


def test_denoise_chfirst_unpack_exact() -> None:
    """Verify channel-first 2x2 pixel-shuffle unpack matches channel-last unpack bit-for-bit."""
    import torch
    from tt_cryo.pick.denoise import (
        _unpack_p2s_2x2_chfirst_f32,
        _unpack_p2s_2x2_f32,
    )

    torch.manual_seed(99)
    hw_last = torch.randn(1, 1, 16 * 24, 4).to(torch.bfloat16)
    ch_first = hw_last.transpose(-2, -1).contiguous()
    out_ref = _unpack_p2s_2x2_f32(hw_last, 1, 32, 48)
    out_got = _unpack_p2s_2x2_chfirst_f32(ch_first, 1, 32, 48)
    assert np.array_equal(out_ref, out_got)


def test_denoise_reflect_indices_and_numpy_bf16_pack_exact():
    """Per-tile reflect index map and uint32 RNE bf16 s2d/p2s match reference bit-for-bit."""
    from tt_cryo.pick._common import bf16_torch_to_float32, float32_to_bf16_torch
    from tt_cryo.pick.denoise import (
        _pack_s2d_2x2_bf16,
        _pack_s2d_2x2_bf16_np,
        _reflect_indices,
        _unpack_p2s_2x2_chfirst_f32,
    )

    rng = np.random.default_rng(11)
    for h, w, ps, pad in [(173, 197, 64, 32), (17, 19, 32, 32)]:
        arr = rng.normal(size=(h, w)).astype(np.float32)
        ny = max(1, (h + ps - 1) // ps)
        nx = max(1, (w + ps - 1) // ps)
        pb, pr = ny * ps - h, nx * ps - w
        padded = np.pad(arr, ((pad, pad + pb), (pad, pad + pr)), mode="reflect")
        iy = _reflect_indices(h, pad, pad + pb)
        ix = _reflect_indices(w, pad, pad + pr)
        tile = ps + 2 * pad
        for y0 in (0, (ny - 1) * ps):
            for x0 in (0, (nx - 1) * ps):
                got = np.take(arr[iy[y0 : y0 + tile]], ix[x0 : x0 + tile], axis=1)
                assert np.array_equal(got, padded[y0 : y0 + tile, x0 : x0 + tile])

    x = rng.normal(size=(1, 64, 64)).astype(np.float32)
    ref_p = _pack_s2d_2x2_bf16(float32_to_bf16_torch(x), 1, 64, 64)
    got_p = _pack_s2d_2x2_bf16_np(x, 1, 64, 64)
    assert torch.equal(ref_p.view(torch.uint16), got_p.view(torch.uint16))

    t_cf = torch.randn(1, 4, 32, 32).to(torch.bfloat16)
    ref_u = bf16_torch_to_float32(
        t_cf.reshape(1, 2, 2, 32, 32).permute(0, 3, 1, 4, 2).reshape(1, 64, 64).contiguous()
    )
    got_u = _unpack_p2s_2x2_chfirst_f32(t_cf, 1, 64, 64)
    assert np.array_equal(ref_u, got_u)


def test_fast_host_kernels_bit_exact():
    """All C/OpenMP host kernels in _fast_host match NumPy/PyTorch references bit-for-bit."""
    import torch
    from tt_cryo.pick._common import float32_to_bf16_torch
    from tt_cryo.pick._fast_host import (
        batch_s2d_2x2_bf16_fast,
        denoise_prep_tile_s2d_bf16_fast,
        denoise_unpack_p2s_chfirst_write_f32_fast,
        std_mean_f32_fast,
        topaz_prep_zero_padded_s2d_bf16_fast,
    )
    from tt_cryo.pick.denoise import (
        _pack_s2d_2x2_bf16,
        _reflect_indices,
        _unpack_p2s_2x2_chfirst_f32,
    )

    rng = np.random.default_rng(77)

    # 1. std_mean_f32_fast
    arr = rng.normal(loc=3.5, scale=2.25, size=(123, 157)).astype(np.float32)
    res_sm = std_mean_f32_fast(arr)
    assert res_sm is not None
    sd_got, mu_got = res_sm
    mu_ref = float(arr.astype(np.float64).mean())
    sd_ref = float(arr.astype(np.float64).std())
    assert abs(mu_got - mu_ref) < 1e-6
    assert abs(sd_got - sd_ref) < 1e-6

    # 2. denoise_prep_tile_s2d_bf16_fast (both reflected border tile and interior fast path)
    h, w, ps, pad = 95, 113, 64, 16
    tile = ps + 2 * pad
    iy = _reflect_indices(h, pad, pad + 32).astype(np.int64)
    ix = _reflect_indices(w, pad, pad + 32).astype(np.int64)
    inv_sd = 1.0 / sd_ref
    out_buf = torch.empty((1, tile // 2, tile // 2, 4), dtype=torch.bfloat16)
    ok = denoise_prep_tile_s2d_bf16_fast(
        arr, iy, ix, 0, 0, pad, tile, mu_ref, inv_sd, True, out_buf.view(torch.uint16).numpy()
    )
    assert ok is True
    tile_ref = (np.take(arr[iy[:tile]], ix[:tile], axis=1) - np.float32(mu_ref)) * np.float32(inv_sd)
    ref_t = _pack_s2d_2x2_bf16(float32_to_bf16_torch(tile_ref[None]), 1, tile, tile)
    assert torch.equal(out_buf.view(torch.uint16), ref_t.view(torch.uint16))

    # 3. denoise_unpack_p2s_chfirst_write_f32_fast
    t_cf = torch.randn(1, 4, tile // 2, tile // 2).to(torch.bfloat16)
    dst_got = np.zeros((h, w), dtype=np.float32)
    ok = denoise_unpack_p2s_chfirst_write_f32_fast(
        t_cf.view(torch.uint16).numpy(), tile // 2, tile // 2, pad, 40, 50, dst_got, 10, 12, sd_ref, mu_ref, True
    )
    assert ok is True
    ref_tile = _unpack_p2s_2x2_chfirst_f32(t_cf, 1, tile, tile)[0] * np.float32(sd_ref) + np.float32(mu_ref)
    assert np.allclose(dst_got[10:50, 12:62], ref_tile[pad : pad + 40, pad : pad + 50], rtol=1e-6, atol=1e-6)

    # 4. batch_s2d_2x2_bf16_fast
    imgs = rng.normal(size=(9, 64, 64)).astype(np.float32)
    s2d_got = torch.empty((1, 1, 9 * 32 * 32, 4), dtype=torch.bfloat16)
    ok = batch_s2d_2x2_bf16_fast(imgs, s2d_got.view(torch.uint16).numpy())
    assert ok is True
    s2d_ref = _pack_s2d_2x2_bf16(float32_to_bf16_torch(imgs), 9, 64, 64).reshape(1, 1, 9 * 32 * 32, 4)
    assert torch.equal(s2d_got.view(torch.uint16), s2d_ref.view(torch.uint16))

    # 5. topaz_prep_zero_padded_s2d_bf16_fast (strided + outer-phase offsets)
    img2 = rng.normal(size=(83, 91)).astype(np.float32)
    pad_t = 36
    x_pad = np.pad(img2, ((pad_t, pad_t), (pad_t, pad_t)), mode="constant")
    for hs, ws, y_off, x_off in [(40, 44, -pad_t, -pad_t), (30, 32, -pad_t + 1, -pad_t + 3)]:
        got_z = torch.empty((1, 1, hs * ws, 4), dtype=torch.bfloat16)
        ok = topaz_prep_zero_padded_s2d_bf16_fast(img2, y_off, x_off, hs, ws, got_z.view(torch.uint16).numpy())
        assert ok is True
        y_idx = y_off + pad_t + np.arange(2 * hs)
        x_idx = x_off + pad_t + np.arange(2 * ws)
        ref_2d = np.zeros((2 * hs, 2 * ws), dtype=np.float32)
        ym = (y_idx >= 0) & (y_idx < x_pad.shape[0])
        xm = (x_idx >= 0) & (x_idx < x_pad.shape[1])
        ref_2d[np.ix_(ym, xm)] = x_pad[np.ix_(y_idx[ym], x_idx[xm])]
        ref_z = _pack_s2d_2x2_bf16(float32_to_bf16_torch(ref_2d[None]), 1, 2 * hs, 2 * ws).reshape(1, 1, hs * ws, 4)
        assert torch.equal(got_z.view(torch.uint16), ref_z.view(torch.uint16))

    # 6. fp32_to_bf16_fast
    from tt_cryo.pick._fast_host import batch_quantize_u8_lut_fast, fp32_to_bf16_fast

    got_bf16 = torch.empty(arr.shape, dtype=torch.bfloat16)
    assert fp32_to_bf16_fast(arr, got_bf16.view(torch.uint16).numpy()) is True
    assert torch.equal(got_bf16.view(torch.uint16), float32_to_bf16_torch(arr).view(torch.uint16))

    # 7. batch_quantize_u8_lut_fast (4x2 s2d + 8-bank bf16 LUT)
    imgs_q = rng.normal(loc=0.5, scale=1.7, size=(16, 64, 64)).astype(np.float32)
    buf_u8 = np.zeros((16 + 8, 4096), dtype=np.uint8)
    assert batch_quantize_u8_lut_fast(imgs_q, buf_u8) is True
    lo, hi = float(imgs_q.min()), float(imgs_q.max())
    span = max(hi - lo, 1e-8)
    q_ref = np.clip(np.rint((imgs_q - lo) * (255.0 / span)), 0, 255).astype(np.uint8)
    q_ref_s2d = q_ref.reshape(16, 16, 4, 32, 2).transpose(0, 1, 3, 2, 4).reshape(16, 4096)
    assert int(np.abs(buf_u8[:16].astype(np.int32) - q_ref_s2d.astype(np.int32)).max()) <= 1
    for bank in range(1, 8):
        assert np.array_equal(buf_u8[16 + bank, :512], buf_u8[16, :512])


def test_has_multi_cq_detection_and_cache():
    """has_multi_cq detects num_hw_cqs() cleanly and clear_multi_cq_cache invalidates it."""
    from tt_cryo.pick._common import clear_multi_cq_cache, has_multi_cq

    class _FakeDev:
        def __init__(self, n: int):
            self._n = n

        def num_hw_cqs(self) -> int:
            return self._n

    d2 = _FakeDev(2)
    d1 = _FakeDev(1)
    try:
        assert has_multi_cq(d2) is True
        assert has_multi_cq(d1) is False
        d2._n = 1
        # Cached until cleared
        assert has_multi_cq(d2) is True
        clear_multi_cq_cache(d2)
        assert has_multi_cq(d2) is False
    finally:
        clear_multi_cq_cache(d2)
        clear_multi_cq_cache(d1)


@pytest.mark.skipif(
    os.environ.get("TT_CRYO_DEVICE_TESTS") != "1",
    reason="Set TT_CRYO_DEVICE_TESTS=1 with TT_VISIBLE_DEVICES=<card> to run Blackhole device parity tests",
)
def test_blackhole_2cq_pipelining_all_three():
    """End-to-end 2-CQ ping-pong parity across Topaz, Topaz-Denoise, and ClassRanker on Blackhole."""
    import ttnn

    from tt_cryo.pick._common import (
        clear_multi_cq_cache,
        compute_pcc,
        has_multi_cq,
        open_device,
    )
    from tt_cryo.pick.class_ranker import TTNNClassRanker, load_torch_class_ranker, score_classes_torch
    from tt_cryo.pick.denoise import TTNNTopazDenoiser, denoise_micrograph, load_torch_denoiser
    from tt_cryo.pick.topaz import TTNNTopazPicker, load_torch_topaz

    chip = int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])
    dev = open_device(chip)
    try:
        assert has_multi_cq(dev) is True
        rng = np.random.default_rng(123)

        # 1. ClassRanker 2-CQ multi-chunk streaming (192 classes, chunk_size=64 -> 3 chunks)
        imgs = rng.standard_normal((192, 64, 64)).astype(np.float32) * 0.5
        feats = rng.standard_normal((192, 24)).astype(np.float32) * 0.2
        net_cr = load_torch_class_ranker()
        cr_pt = score_classes_torch(imgs, feats, model=net_cr)
        eng_cr = TTNNClassRanker(dev)
        cr_tt = eng_cr.score_batch(imgs, feats, chunk_size=64)
        eng_cr.release_traces()
        assert not np.isnan(cr_tt).any()
        assert compute_pcc(cr_tt, cr_pt) >= 0.995

        # 2. Topaz 2-CQ batched dense + strided
        mic_s = rng.standard_normal((128, 128)).astype(np.float32)
        mic_b = [mic_s, np.flip(mic_s, 0).copy(), np.flip(mic_s, 1).copy()]
        net_top = load_torch_topaz("resnet8_u64")
        with torch.no_grad():
            ref_d = net_top(torch.from_numpy(mic_s)[None, None], mode="dense")[0, 0].numpy()
            ref_s = net_top(torch.from_numpy(mic_s)[None, None], mode="strided")[0, 0].numpy()
        eng_top = TTNNTopazPicker(dev, model_name="resnet8_u64")
        got_d = eng_top.score_batch(mic_b, mode="dense")
        got_s = eng_top.score_batch(mic_b, mode="strided")
        eng_top.release_traces()
        assert not np.isnan(got_d[0]).any() and not np.isnan(got_s[0]).any()
        assert compute_pcc(got_d[0], ref_d) >= 0.999
        assert compute_pcc(got_s[0], ref_s) >= 0.999

        # 3. Topaz-Denoise 2-CQ multi-tile unet-small (4 tiles at patch_size=512, padding=96)
        crop = rng.standard_normal((640, 640)).astype(np.float32)
        net_dn = load_torch_denoiser("unet-small")
        ref_dn = denoise_micrograph(crop, net_dn, patch_size=512, padding=96)
        eng_dn = TTNNTopazDenoiser(dev, model_name="unet-small")
        got_dn = denoise_micrograph(crop, eng_dn, patch_size=512, padding=96)
        eng_dn.release_traces()
        assert not np.isnan(got_dn).any()
        assert compute_pcc(got_dn, ref_dn) >= 0.999
    finally:
        clear_multi_cq_cache(dev)
        ttnn.close_device(dev)
