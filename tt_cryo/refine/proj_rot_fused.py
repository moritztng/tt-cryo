"""Fused in-L1 SFPU lane-fold sources for proj_rot (FOLD=4).

Reduces the 1,024 float32 lane sums of each (orientation, translation) tile inside
proj_rot using local L1-to-L1 NOC gathers and two SFPU add_binary_tile stages
(1024 -> 128 -> 32 lanes) followed by a 32-element exact fixed-point reduction on
the writer core, eliminating the 1 GB-scale DRAM roundtrip of fold_lanes_fp32.
"""
from __future__ import annotations

from pathlib import Path

_COMPUTE_CACHE: str | None = None
_WRITER_CACHE: str | None = None

_COMPUTE_FOLD_HELPER = r"""
constexpr uint32_t cb_fin = 20, cb_fout = 21;

inline void fold_group_l1() {
    cb_wait_front(cb_fin, 8);
    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_fin);
    copy_tile(cb_fin, 0, 0);
    add_binary_tile_init();
    for (uint32_t s = 1; s < 8; ++s) {
        copy_tile(cb_fin, s, 1);
        add_binary_tile(0, 1, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_fout, 1);
    pack_tile(0, cb_fout);
    tile_regs_release();
    cb_pop_front(cb_fin, 8);
    cb_push_back(cb_fout, 1);

    cb_wait_front(cb_fin, 8);
    tile_regs_acquire();
    copy_tile_to_dst_init_short(cb_fin);
    copy_tile(cb_fin, 0, 0);
    add_binary_tile_init();
    for (uint32_t s = 1; s < 4; ++s) {
        copy_tile(cb_fin, s, 1);
        add_binary_tile(0, 1, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_fout, 1);
    pack_tile(0, cb_fout);
    tile_regs_release();
    cb_pop_front(cb_fin, 8);
    cb_push_back(cb_fout, 1);
}
"""

_WRITER_FOLD4_BRANCH = r"""        } else if constexpr (FOLD == 4) {
            const uint32_t fl0 = get_write_ptr(cb_fold);
            uint32_t* f = reinterpret_cast<uint32_t*>(fl0);
            const uint32_t tot_n = (r_ni < NG * T) ? r_ni : (NG * T);
            for (uint32_t idx = 0; idx < tot_n; idx += 8) {
                const uint32_t k = (tot_n - idx < 8) ? (tot_n - idx) : 8;
                cb_reserve_back(cb_fin, 8);
                const uint32_t fin_l1 = get_write_ptr(cb_fin);
                for (uint32_t i = 0; i < k; ++i) {
                    cb_wait_front(cb_out, 1);
                    const uint32_t src_tile = get_read_ptr(cb_out);
                    for (uint32_t s = 0; s < 8; ++s) {
                        noc_async_read(get_noc_addr(src_tile + s * 512), fin_l1 + s * PAGE + i * 512, 512);
                    }
                    noc_async_read_barrier();
                    cb_pop_front(cb_out, 1);
                }
                cb_push_back(cb_fin, 8);

                cb_wait_front(cb_fout, 1);
                const uint32_t fout_l1 = get_read_ptr(cb_fout);
                cb_reserve_back(cb_fin, 8);
                const uint32_t fin2_l1 = get_write_ptr(cb_fin);
                for (uint32_t c = 0; c < 4; ++c) {
                    const uint32_t dst_tile = fin2_l1 + c * PAGE;
                    for (uint32_t i = 0; i < k; ++i) {
                        noc_async_read(get_noc_addr(fout_l1 + i * 512 + c * 128), dst_tile + i * 128, 128);
                    }
                }
                noc_async_read_barrier();
                cb_pop_front(cb_fout, 1);
                cb_push_back(cb_fin, 8);

                cb_wait_front(cb_fout, 1);
                const uint32_t* red = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_fout));
                asm volatile("" ::: "memory");
                for (uint32_t i = 0; i < k; ++i) {
                    const uint32_t* row = red + i * 32;
                    uint32_t lo = 0, hi = 0, ovf = 0;
                    for (uint32_t j = 0; j < 32; ++j) {
                        const uint32_t b = row[j];
                        if ((b << 1) == 0u) continue;
                        const uint32_t e = b >> 23;
                        if (e > 139u || (b >> 31)) {
                            ovf = 1u;
                            break;
                        }
                        const uint32_t m = (b & 0x7fffffu) | 0x800000u;
                        uint32_t al, ah = 0;
                        if (e >= 110u) {
                            const uint32_t sh = e - 110u;
                            al = m << sh;
                            ah = sh > 8u ? (m >> (32u - sh)) : 0u;
                        } else if (e > 86u) {
                            al = m >> (110u - e);
                        } else {
                            continue;
                        }
                        lo += al;
                        hi += ah + (lo < al ? 1u : 0u);
                    }
                    if (!ovf) {
                        f[idx + i] = u64_to_f32_m40(lo, hi);
                    } else {
                        const float* frow = reinterpret_cast<const float*>(row);
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        for (uint32_t j = 0; j < 32; j += 4) {
                            s0 += frow[j]; s1 += frow[j + 1]; s2 += frow[j + 2]; s3 += frow[j + 3];
                        }
                        float tot = (s0 + s1) + (s2 + s3);
                        union { float fv; uint32_t uv; } u;
                        u.fv = tot;
                        f[idx + i] = u.uv;
                    }
                }
                cb_pop_front(cb_fout, 1);
            }
            asm volatile("" ::: "memory");
            noc_async_write_page(o, so, fl0);
            noc_async_writes_flushed();
"""


def get_fused_fold_sources(rot_dir: Path) -> tuple[str, str]:
    """Return (compute_src, writer_src) with FOLD=4 in-L1 SFPU lane reduction enabled."""
    global _COMPUTE_CACHE, _WRITER_CACHE
    if _COMPUTE_CACHE is not None and _WRITER_CACHE is not None:
        return _COMPUTE_CACHE, _WRITER_CACHE

    csrc = (rot_dir / "compute.cpp").read_text()
    anchor_c1 = "    const uint32_t cb_o = last ? cb_out : cb_acc;\n"
    assert anchor_c1 in csrc, "proj_rot compute.cpp anchor_c1 missing"
    csrc = csrc.replace(
        "inline void d2(uint32_t T, uint32_t NG, uint32_t r_ni, bool first, bool last, bool own_a) {",
        _COMPUTE_FOLD_HELPER + "\ninline void d2(uint32_t T, uint32_t NG, uint32_t r_ni, bool first, bool last, bool own_a) {",
        1,
    )
    csrc = csrc.replace(
        anchor_c1,
        anchor_c1 + "    uint32_t emitted = 0;\n",
        1,
    )
    anchor_c2 = "            cb_push_back(cb_o, 1);\n            if (!first) cb_pop_front(cb_acc, 1);\n        }\n"
    assert anchor_c2 in csrc, "proj_rot compute.cpp anchor_c2 missing"
    csrc = csrc.replace(
        anchor_c2,
        "            cb_push_back(cb_o, 1);\n"
        "            if (!first) cb_pop_front(cb_acc, 1);\n"
        "            if (last) {\n"
        "                ++emitted;\n"
        "                if (emitted == 8 || (g + 1 == ng_r && t + 1 == tg)) {\n"
        "                    fold_group_l1();\n"
        "                    emitted = 0;\n"
        "                }\n"
        "            }\n"
        "        }\n",
        1,
    )

    wsrc = (rot_dir / "writer.cpp").read_text()
    anchor_w1 = "    constexpr uint32_t cb_stage = 3, cb_rot = 9, cb_flag = 12, cb_out = 16, cb_fold = 18, cb_map = 19;\n"
    assert anchor_w1 in wsrc, "proj_rot writer.cpp anchor_w1 missing"
    wsrc = wsrc.replace(
        anchor_w1,
        anchor_w1 + "    constexpr uint32_t cb_fin = 20, cb_fout = 21;\n",
        1,
    )
    anchor_w2 = "    const auto so = TensorAccessor(\n        o_args, get_common_arg_val<uint32_t>(0), (FOLD == 2 || FOLD == 3 || FOLD == 5) ? ROW : FOLD ? 256 * NG : PAGE);\n"
    assert anchor_w2 in wsrc, "proj_rot writer.cpp anchor_w2 missing"
    wsrc = wsrc.replace(
        anchor_w2,
        "    const auto so = TensorAccessor(\n"
        "        o_args, get_common_arg_val<uint32_t>(0),\n"
        "        (FOLD == 4) ? 64 * NG : (FOLD == 2 || FOLD == 3 || FOLD == 5) ? ROW : FOLD ? 256 * NG : PAGE);\n",
        1,
    )
    anchor_w3 = "        } else if constexpr (FOLD == 1) {\n"
    assert anchor_w3 in wsrc, "proj_rot writer.cpp anchor_w3 missing"
    wsrc = wsrc.replace(anchor_w3, _WRITER_FOLD4_BRANCH + anchor_w3, 1)

    _COMPUTE_CACHE, _WRITER_CACHE = csrc, wsrc
    return _COMPUTE_CACHE, _WRITER_CACHE


def get_fused_fold_paths(rot_dir):
    """Materialize fused FOLD=4 compute.cpp and writer.cpp on disk under refine/kernels/proj_rot_fused
    so tt-metal uses FILE_PATH and persistent JIT caching."""
    kdir = Path(__file__).resolve().parent / "kernels" / "proj_rot_fused"
    kdir.mkdir(parents=True, exist_ok=True)
    c_src, w_src = get_fused_fold_sources(rot_dir)
    c_path = kdir / "compute.cpp"
    w_path = kdir / "writer.cpp"
    if not c_path.exists() or c_path.read_text() != c_src:
        c_path.write_text(c_src)
    if not w_path.exists() or w_path.read_text() != w_src:
        w_path.write_text(w_src)
    return str(c_path), str(w_path)
