"""RELION-5 STAR file exporter for ``tt-microscopy live``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tt_microscopy.io.star import StarBlock, read_star, write_star
from tt_microscopy.live.config import LiveConfig
from tt_microscopy.live.state import LiveStateStore


def _optics_block(config: LiveConfig) -> StarBlock:
    return StarBlock(
        name="optics",
        columns=[
            "_rlnOpticsGroupName",
            "_rlnOpticsGroup",
            "_rlnMicrographOriginalPixelSize",
            "_rlnMicrographPixelSize",
            "_rlnVoltage",
            "_rlnSphericalAberration",
            "_rlnAmplitudeContrast",
            "_rlnImagePixelSize",
            "_rlnImageSize",
        ],
        rows=[
            {
                "_rlnOpticsGroupName": "opticsGroup1",
                "_rlnOpticsGroup": 1,
                "_rlnMicrographOriginalPixelSize": float(config.pixel_size),
                "_rlnMicrographPixelSize": float(config.pixel_size),
                "_rlnVoltage": float(config.voltage_kv),
                "_rlnSphericalAberration": float(config.cs_mm),
                "_rlnAmplitudeContrast": 0.1,
                "_rlnImagePixelSize": float(config.pixel_size),
                "_rlnImageSize": int(config.box_size),
            }
        ],
    )


def export_star_files(
    store: LiveStateStore,
    config: LiveConfig,
    *,
    export_dir: str | Path | None = None,
    include_rejected: bool = False,
) -> dict[str, Any]:
    """Export RELION-5 ``micrographs_ctf.star``, ``particles.star``, and ``selected_classes.star``."""
    target_dir = Path(export_dir) if export_dir is not None else (config.out_dir / "exports")
    target_dir.mkdir(parents=True, exist_ok=True)

    movies = store.completed_movies(qc_only=not include_rejected)
    optics = _optics_block(config)

    # 1. micrographs_ctf.star
    mic_rows: list[dict[str, Any]] = []
    for m in movies:
        mic_path = m.get("micrograph_path") or m.get("path")
        mic_rows.append(
            {
                "_rlnMicrographName": str(mic_path),
                "_rlnOpticsGroup": 1,
                "_rlnDefocusU": float(m.get("defocus_u_a") or 0.0),
                "_rlnDefocusV": float(m.get("defocus_v_a") or 0.0),
                "_rlnDefocusAngle": float(m.get("defocus_angle_deg") or 0.0),
                "_rlnCtfMaxResolution": float(m.get("ctf_max_res_a") or 99.0),
                "_rlnCtfFigureOfMerit": float(m.get("ctf_fit_cc") or 0.0),
                "_rlnAccumMotionTotal": float(m.get("total_motion_a") or 0.0),
                "_rlnAccumMotionEarly": float(m.get("early_motion_a") or 0.0),
                "_rlnAccumMotionLate": float(m.get("late_motion_a") or 0.0),
            }
        )
    mic_block = StarBlock(
        name="micrographs",
        columns=[
            "_rlnMicrographName",
            "_rlnOpticsGroup",
            "_rlnDefocusU",
            "_rlnDefocusV",
            "_rlnDefocusAngle",
            "_rlnCtfMaxResolution",
            "_rlnCtfFigureOfMerit",
            "_rlnAccumMotionTotal",
            "_rlnAccumMotionEarly",
            "_rlnAccumMotionLate",
        ],
        rows=mic_rows,
    )
    mic_star = write_star(target_dir / "micrographs_ctf.star", {"optics": optics, "micrographs": mic_block})

    # 2. particles.star
    particle_rows: list[dict[str, Any]] = []
    for m in movies:
        coords_path = m.get("coords_path")
        if not coords_path or not Path(coords_path).is_file():
            continue
        try:
            blocks = read_star(coords_path)
        except Exception:
            continue
        cblock = next((b for b in blocks.values() if b.rows), None)
        if cblock is None:
            continue
        mic_name = str(m.get("micrograph_path") or m.get("path"))
        df_u = float(m.get("defocus_u_a") or 0.0)
        df_v = float(m.get("defocus_v_a") or 0.0)
        df_ang = float(m.get("defocus_angle_deg") or 0.0)
        for row in cblock.rows:
            particle_rows.append(
                {
                    "_rlnMicrographName": mic_name,
                    "_rlnCoordinateX": float(row.get("_rlnCoordinateX", 0.0)),
                    "_rlnCoordinateY": float(row.get("_rlnCoordinateY", 0.0)),
                    "_rlnAutopickFigureOfMerit": float(row.get("_rlnAutopickFigureOfMerit", 0.0)),
                    "_rlnOpticsGroup": 1,
                    "_rlnDefocusU": df_u,
                    "_rlnDefocusV": df_v,
                    "_rlnDefocusAngle": df_ang,
                }
            )
    part_block = StarBlock(
        name="particles",
        columns=[
            "_rlnMicrographName",
            "_rlnCoordinateX",
            "_rlnCoordinateY",
            "_rlnAutopickFigureOfMerit",
            "_rlnOpticsGroup",
            "_rlnDefocusU",
            "_rlnDefocusV",
            "_rlnDefocusAngle",
        ],
        rows=particle_rows,
    )
    part_star = write_star(target_dir / "particles.star", {"optics": optics, "particles": part_block})

    # 3. selected_classes.star
    latest_round = store.latest_class2d_round()
    sel_rows: list[dict[str, Any]] = []
    if latest_round and latest_round.get("classes"):
        mrcs_ref = str(latest_round.get("mrcs_path") or "classes.mrcs")
        for cls in latest_round["classes"]:
            if cls.get("selected"):
                cid = int(cls.get("class_id", 1))
                sel_rows.append(
                    {
                        "_rlnReferenceImage": f"{cid:06d}@{mrcs_ref}",
                        "_rlnClassDistribution": float(cls.get("distribution", 0.0)),
                        "_rlnEstimatedResolution": float(cls.get("resolution_a", 99.0)),
                        "_rlnClassScore": float(cls.get("score", 0.0)),
                        "_rlnClassNumber": cid,
                    }
                )
    sel_block = StarBlock(
        name="model_classes",
        columns=[
            "_rlnReferenceImage",
            "_rlnClassDistribution",
            "_rlnEstimatedResolution",
            "_rlnClassScore",
            "_rlnClassNumber",
        ],
        rows=sel_rows,
    )
    sel_star = write_star(target_dir / "selected_classes.star", {"model_classes": sel_block})

    return {
        "export_dir": str(target_dir),
        "micrographs_ctf_star": str(mic_star),
        "particles_star": str(part_star),
        "selected_classes_star": str(sel_star),
        "num_micrographs": len(mic_rows),
        "num_particles": len(particle_rows),
        "num_selected_classes": len(sel_rows),
        "class2d_round": latest_round["round_num"] if latest_round else 0,
    }
