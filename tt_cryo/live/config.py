"""Configuration, QuietBox 2 4-chip lane partitioning, and hardware telemetry for live streaming."""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from tt_cryo.primitives.device import SYSFS, scan_devices

SUPPORTED_MOVIE_EXTENSIONS: tuple[str, ...] = (".eer", ".tif", ".tiff", ".mrc", ".mrcs")


@dataclass
class QCCriteria:
    """Micrograph quality-control thresholds for live filtering.

    Every min/max bound is independently optional (``None`` means unbounded),
    avoiding accidental two-sided cutoffs when an operator sets only one bound.
    """

    max_total_motion_a: float | None = 150.0
    min_total_motion_a: float | None = None
    max_astigmatism_a: float | None = 1000.0
    min_astigmatism_a: float | None = None
    max_ctf_res_a: float | None = 8.0
    min_ctf_res_a: float | None = None
    defocus_min_a: float | None = 3000.0
    defocus_max_a: float | None = 40000.0
    max_ice_score: float | None = 1.5
    min_ice_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def update_from_dict(self, partial: dict[str, Any]) -> QCCriteria:
        """Apply partial threshold updates; ``None`` clears a bound without touching the opposite bound."""
        valid_fields = {
            "max_total_motion_a",
            "min_total_motion_a",
            "max_astigmatism_a",
            "min_astigmatism_a",
            "max_ctf_res_a",
            "min_ctf_res_a",
            "defocus_min_a",
            "defocus_max_a",
            "max_ice_score",
            "min_ice_score",
        }
        for key, raw in partial.items():
            if key not in valid_fields:
                continue
            if raw is None or raw == "":
                setattr(self, key, None)
            else:
                setattr(self, key, float(raw))
        return self


def evaluate_movie_qc(movie: dict[str, Any], criteria: QCCriteria) -> tuple[bool, list[str]]:
    """Evaluate a movie record against ``QCCriteria`` and return ``(qc_pass, reasons)``."""
    reasons: list[str] = []

    motion = movie.get("total_motion_a")
    if motion is not None:
        mval = float(motion)
        if criteria.max_total_motion_a is not None and mval > criteria.max_total_motion_a:
            reasons.append(f"motion {mval:.1f} A > {criteria.max_total_motion_a:.1f} A")
        if criteria.min_total_motion_a is not None and mval < criteria.min_total_motion_a:
            reasons.append(f"motion {mval:.1f} A < {criteria.min_total_motion_a:.1f} A")

    astig = movie.get("astigmatism_a")
    if astig is not None:
        aval = float(astig)
        if criteria.max_astigmatism_a is not None and aval > criteria.max_astigmatism_a:
            reasons.append(f"astigmatism {aval:.0f} A > {criteria.max_astigmatism_a:.0f} A")
        if criteria.min_astigmatism_a is not None and aval < criteria.min_astigmatism_a:
            reasons.append(f"astigmatism {aval:.0f} A < {criteria.min_astigmatism_a:.0f} A")

    ctf_res = movie.get("ctf_max_res_a")
    if ctf_res is not None:
        cval = float(ctf_res)
        if criteria.max_ctf_res_a is not None and cval > criteria.max_ctf_res_a:
            reasons.append(f"ctf_fit {cval:.2f} A > {criteria.max_ctf_res_a:.2f} A")
        if criteria.min_ctf_res_a is not None and cval < criteria.min_ctf_res_a:
            reasons.append(f"ctf_fit {cval:.2f} A < {criteria.min_ctf_res_a:.2f} A")

    df_u = movie.get("defocus_u_a")
    df_v = movie.get("defocus_v_a")
    if df_u is not None and df_v is not None:
        mean_df = 0.5 * (float(df_u) + float(df_v))
        if criteria.defocus_min_a is not None and mean_df < criteria.defocus_min_a:
            reasons.append(f"defocus {mean_df:.0f} A < {criteria.defocus_min_a:.0f} A")
        if criteria.defocus_max_a is not None and mean_df > criteria.defocus_max_a:
            reasons.append(f"defocus {mean_df:.0f} A > {criteria.defocus_max_a:.0f} A")

    ice = movie.get("ice_score")
    if ice is not None:
        ival = float(ice)
        if criteria.max_ice_score is not None and ival > criteria.max_ice_score:
            reasons.append(f"ice_score {ival:.2f} > {criteria.max_ice_score:.2f}")
        if criteria.min_ice_score is not None and ival < criteria.min_ice_score:
            reasons.append(f"ice_score {ival:.2f} < {criteria.min_ice_score:.2f}")

    return len(reasons) == 0, reasons


@dataclass
class LiveConfig:
    """Runtime configuration for ``tt-cryo live``."""

    watch_dir: Path
    out_dir: Path
    pixel_size: float = 1.0
    voltage_kv: float = 300.0
    cs_mm: float = 2.7
    dose_e_per_a2: float = 40.0
    devices: list[int] = field(default_factory=lambda: [0, 1, 2, 3])
    host: str = "127.0.0.1"
    port: int = 8765
    small_particle: bool = False
    denoise: bool = False
    denoise_model: str = "unet-small"
    pick_model: str = "resnet8_u64"
    pick_scale: int = 4
    pick_threshold: float = 0.0
    pick_radius: int = 8
    box_size: int = 256
    particle_diameter_a: float = 180.0
    class2d_k: int = 50
    class2d_iter: int = 50
    class2d_vdam: bool = True
    class2d_min_particles: int = 500
    class2d_interval_particles: int = 500
    class2d_interval_movies: int = 25
    rank_threshold: float = 0.5
    poll_interval_s: float = 1.0
    stable_seconds: float = 2.0
    recursive_watch: bool = True
    backend: str = "auto"  # auto | ttnn | torch | cpu
    motioncorr_backend: str = "auto"  # auto | blackhole | relion | numpy
    gain_path: str | None = None
    rot_gain: int = 0
    flip_gain: int = 0
    defect_file: str | None = None
    fmint_path: str | None = None
    eer_grouping: int | None = None
    eer_sampling: int = 1
    relion_bin: str | None = None
    ctffind_exe: str | None = None
    threads: int = 4
    dry_run: bool = False
    qc: QCCriteria = field(default_factory=QCCriteria)

    def __post_init__(self) -> None:
        self.watch_dir = Path(self.watch_dir)
        self.out_dir = Path(self.out_dir)
        if self.pixel_size <= 0:
            raise ValueError(f"pixel_size must be positive, got {self.pixel_size}")
        if self.voltage_kv <= 0:
            raise ValueError(f"voltage_kv must be positive, got {self.voltage_kv}")
        if self.port < 0 or self.port > 65535:
            raise ValueError(f"port must be in 0..65535, got {self.port}")
        if self.backend not in ("auto", "ttnn", "torch", "cpu"):
            raise ValueError(f"Unsupported backend {self.backend!r}")
        if self.small_particle:
            self.apply_small_particle_preset()

    def apply_small_particle_preset(self) -> None:
        """Enable denoise-assisted picking and tighter defaults for noisy <100 kDa targets."""
        self.small_particle = True
        self.denoise = True
        if self.particle_diameter_a > 140.0:
            self.particle_diameter_a = 120.0
        if self.pick_radius > 6:
            self.pick_radius = 6
        if self.qc.max_ctf_res_a is None or self.qc.max_ctf_res_a > 6.0:
            self.qc.max_ctf_res_a = 6.0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["watch_dir"] = str(self.watch_dir)
        data["out_dir"] = str(self.out_dir)
        return data


def parse_devices_arg(raw: str | list[int] | None) -> list[int]:
    """Parse ``--devices 0,1,2,3`` into a deduplicated list of chip indices."""
    if raw is None:
        return [0, 1, 2, 3]
    if isinstance(raw, list):
        return [int(x) for x in raw]
    text = raw.strip().lower()
    if not text or text in ("none", "cpu"):
        return []
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        idx = int(part)
        if idx < 0:
            raise ValueError(f"Device index must be >= 0, got {idx}")
        if idx not in out:
            out.append(idx)
    return out


@dataclass(frozen=True)
class LaneAssignment:
    """Explicit Blackhole chip-to-lane partition for QuietBox 2 or smaller hosts."""

    devices: tuple[int, ...]
    motioncorr_chips: tuple[int, ...]
    neural_chips: tuple[int, ...]  # Topaz-Denoise, Topaz Pick, ClassRanker
    class2d_chips: tuple[int, ...]
    mode: str  # "quietbox-4chip" | "dual-chip" | "single-chip" | "cpu-only"

    def to_dict(self) -> dict[str, Any]:
        return {
            "devices": list(self.devices),
            "motioncorr_chips": list(self.motioncorr_chips),
            "neural_chips": list(self.neural_chips),
            "class2d_chips": list(self.class2d_chips),
            "mode": self.mode,
        }


def build_lane_assignment(devices: list[int]) -> LaneAssignment:
    """Partition Blackhole chips across streaming lanes.

    - 4+ chips (QuietBox 2 default): chip 0 MotionCorr, chip 1 Denoise/Pick/Rank, chips 2+ Class2D.
    - 2-3 chips: chip 0 MotionCorr + Neural (time-sliced), chips 1+ Class2D.
    - 1 chip: chip 0 time-sliced across all accelerator stages.
    - 0 chips: CPU-only execution.
    """
    unique = tuple(dict.fromkeys(int(d) for d in devices))
    if not unique:
        return LaneAssignment(
            devices=(),
            motioncorr_chips=(),
            neural_chips=(),
            class2d_chips=(),
            mode="cpu-only",
        )
    if len(unique) >= 4:
        return LaneAssignment(
            devices=unique,
            motioncorr_chips=(unique[0],),
            neural_chips=(unique[1],),
            class2d_chips=unique[2:],
            mode="quietbox-4chip",
        )
    if len(unique) >= 2:
        return LaneAssignment(
            devices=unique,
            motioncorr_chips=(unique[0],),
            neural_chips=(unique[0],),
            class2d_chips=unique[1:],
            mode="dual-chip",
        )
    return LaneAssignment(
        devices=unique,
        motioncorr_chips=(unique[0],),
        neural_chips=(unique[0],),
        class2d_chips=(unique[0],),
        mode="single-chip",
    )


class DeviceScheduler:
    """Explicit per-chip lock & utilization tracker for multi-lane Blackhole streaming."""

    def __init__(self, devices: list[int]) -> None:
        self.plan = build_lane_assignment(devices)
        self._lock = threading.Lock()
        self._chip_locks: dict[int, threading.Lock] = {c: threading.Lock() for c in self.plan.devices}
        self._active_stage: dict[int, str | None] = {c: None for c in self.plan.devices}
        self._busy_seconds: dict[int, float] = {c: 0.0 for c in self.plan.devices}
        self._stage_rr: dict[str, int] = {"motioncorr": 0, "neural": 0, "class2d": 0}
        self._created_at = time.monotonic()

    def chips_for_lane(self, lane: str) -> tuple[int, ...]:
        if lane == "motioncorr":
            return self.plan.motioncorr_chips
        if lane in ("neural", "denoise", "pick", "rank"):
            return self.plan.neural_chips
        if lane == "class2d":
            return self.plan.class2d_chips
        raise ValueError(f"Unknown scheduler lane {lane!r}")

    def acquire(self, lane: str) -> int | None:
        """Acquire a chip for ``lane`` (returns ``None`` in CPU-only mode)."""
        chips = self.chips_for_lane(lane)
        if not chips:
            return None
        key = "neural" if lane in ("denoise", "pick", "rank") else lane
        with self._lock:
            idx = self._stage_rr[key] % len(chips)
            self._stage_rr[key] += 1
            chip = chips[idx]
            chip_lock = self._chip_locks[chip]
        chip_lock.acquire()
        with self._lock:
            self._active_stage[chip] = lane
        return chip

    def release(self, chip: int | None, elapsed_s: float = 0.0) -> None:
        """Release a previously acquired chip and accumulate active compute time."""
        if chip is None:
            return
        with self._lock:
            self._active_stage[chip] = None
            self._busy_seconds[chip] += max(0.0, float(elapsed_s))
            chip_lock = self._chip_locks[chip]
        chip_lock.release()

    def lane_role_label(self, chip: int) -> str:
        roles: list[str] = []
        if chip in self.plan.motioncorr_chips:
            roles.append("MotionCorr")
        if chip in self.plan.neural_chips:
            roles.append("Denoise/Pick/Rank")
        if chip in self.plan.class2d_chips:
            roles.append("Class2D")
        return " + ".join(roles) if roles else "Idle"

    def snapshot(self) -> dict[str, Any]:
        """Return live per-chip utilization, active lane, AICLK, and temperature."""
        sysfs_map = {int(d["index"]): d for d in scan_devices()}
        uptime = max(1e-3, time.monotonic() - self._created_at)
        chips_info: list[dict[str, Any]] = []
        with self._lock:
            active_copy = dict(self._active_stage)
            busy_copy = dict(self._busy_seconds)

        for chip in self.plan.devices:
            dev_info = sysfs_map.get(chip, {})
            aiclk_mhz = dev_info.get("aiclk_mhz")
            temp_c = _read_chip_temp_c(chip)
            util_pct = min(100.0, round(100.0 * busy_copy.get(chip, 0.0) / uptime, 1))
            chips_info.append(
                {
                    "chip": chip,
                    "role": self.lane_role_label(chip),
                    "active_stage": active_copy.get(chip),
                    "busy": active_copy.get(chip) is not None,
                    "utilization_pct": util_pct,
                    "aiclk_mhz": aiclk_mhz,
                    "aiclk_healthy": (aiclk_mhz is not None and aiclk_mhz >= 1300),
                    "temp_c": temp_c,
                    "present": chip in sysfs_map,
                }
            )
        return {
            "mode": self.plan.mode,
            "plan": self.plan.to_dict(),
            "chips": chips_info,
        }


def _read_chip_temp_c(chip: int) -> float | None:
    """Read ASIC temperature in Celsius from sysfs without opening any Tenstorrent device."""
    base = SYSFS / f"tenstorrent!{chip}"
    for attr in ("tt_asic_temp", "asic_temp"):
        p = base / attr
        try:
            raw = float(p.read_text().strip())
            return round(raw / 1000.0 if raw > 200.0 else raw, 1)
        except (OSError, ValueError):
            pass
    hwmon_root = base / "device" / "hwmon"
    if hwmon_root.is_dir():
        for temp_file in sorted(hwmon_root.glob("hwmon*/temp1_input")):
            try:
                return round(float(temp_file.read_text().strip()) / 1000.0, 1)
            except (OSError, ValueError):
                pass
    return None
