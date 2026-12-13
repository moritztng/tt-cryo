"""Run Topaz and MotionCor3 on inputs of several shapes in one process, for the program-cache guard.

ttnn 0.68.0 can hand a program compiled for one shape to a nearby one (tt-metal #45821). This runs the
inputs named by --order (A, B, C are fixed synthetic inputs of different shapes) on one device, writes
every output to --out (.npz, key "<path>_<i>_<name>"), and times --warm warm repeats of the first input
with AICLK sampled during them. compare.py checks a multi-shape order against each input run alone.

    TT_VISIBLE_DEVICES=2 python perf/progcache/multishape.py --chip 2 --order A,B,C,A --out abca.npz
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

MICS = {"A": (512, 512), "B": (480, 544), "C": (520, 504)}        # Topaz input (h, w)
MOVIES = {"A": (8, 1024, 1024), "B": (8, 960, 1088), "C": (8, 1056, 992)}


def _mic(name):
    from tt_cryo.pick.topaz import normalize_micrograph
    rng = np.random.default_rng(ord(name))
    return normalize_micrograph(rng.standard_normal(MICS[name]).astype(np.float32))


def _movie(name):
    t, h, w = MOVIES[name]
    rng = np.random.default_rng(100 + ord(name))
    base = rng.poisson(4.0, (h + 16, w + 16)).astype(np.float32)
    frames = [np.roll(base, (i, -i), (0, 1))[8:8 + h, 8:8 + w] + rng.poisson(1.0, (h, w)) for i in range(t)]
    return np.stack(frames).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chip", type=int, required=True)
    ap.add_argument("--order", required=True, help="comma list of A/B/C")
    ap.add_argument("--paths", default="topaz,motioncor3")
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    order = args.order.split(",")

    import ttnn
    from tt_cryo.pick._common import DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, AiclkSampler
    from tt_cryo.preprocess.motioncorr import MotionCor3Engine, MotionCorrConfig, open_device_2cq

    import tt_cryo
    outs, report = {}, {"order": order, "tt_cryo": tt_cryo.__file__}
    paths = args.paths.split(",")
    if "topaz" in paths:
        from tt_cryo.pick.topaz import TTNNTopazPicker
        from tt_cryo.primitives.device import open_device
        dev = open_device(args.chip, l1_small_size=DEFAULT_L1_SMALL_SIZE, trace_region_size=DEFAULT_TRACE_REGION_SIZE)
        try:
            pk = TTNNTopazPicker(dev, model_name="resnet8_u64")
            for i, n in enumerate(order):
                outs[f"topaz_{i}_{n}"] = np.asarray(pk.score_micrograph(_mic(n), mode="strided"))
            ttnn.synchronize_device(dev)
            a = _mic(order[-1])
            with AiclkSampler(args.chip) as clk:
                t0 = time.perf_counter()
                for _ in range(args.warm):
                    pk.score_micrograph(a, mode="strided")
                ttnn.synchronize_device(dev)
                report["topaz_warm_s"] = (time.perf_counter() - t0) / args.warm
            report["topaz_aiclk"] = clk.summary
            pk.release_traces()
        finally:
            ttnn.close_device(dev)
    if "motioncor3" in paths:
        dev = open_device_2cq(args.chip)
        try:
            eng = MotionCor3Engine(MotionCorrConfig(device_id=args.chip), device=dev)
            for i, n in enumerate(order):
                r = eng.correct(_movie(n))
                outs[f"mc_{i}_{n}_sum"] = r.sum_unweighted
                outs[f"mc_{i}_{n}_shifts"] = r.global_shifts
            mv = _movie(order[-1])
            with AiclkSampler(args.chip) as clk:
                t0 = time.perf_counter()
                for _ in range(args.warm):
                    eng.correct(mv)
                ttnn.synchronize_device(dev)
                report["mc_warm_s"] = (time.perf_counter() - t0) / args.warm
            report["mc_aiclk"] = clk.summary
        finally:
            ttnn.close_device(dev)
    np.savez(args.out, **outs)
    print("PROGCACHE " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
