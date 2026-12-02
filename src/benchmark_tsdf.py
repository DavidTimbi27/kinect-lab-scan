"""Compara nubes históricas y TSDF sin cambiar las poses de las capturas."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from .__main__ import write_report
from .calibrate_depth import historical_baseline
from .model import load_config
from .tsdf import TSDFSettings, fuse_frames, replay_frames


def plane_thickness(before: o3d.geometry.PointCloud, after: o3d.geometry.PointCloud) -> dict:
    """Ajusta un plano por nube en la misma región y mide el residual firmado."""
    if len(before.points) < 3 or len(after.points) < 3:
        raise ValueError("Se requieren al menos tres puntos por nube.")
    o3d.utility.random.seed(17)
    plane, _ = before.segment_plane(0.025, 3, 1200, probability=1.0)
    normal = plane[:3]
    tangent = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
    tangent /= np.linalg.norm(tangent)
    basis = np.stack((tangent, np.cross(normal, tangent)), axis=1)

    def crop(cloud: o3d.geometry.PointCloud) -> tuple[np.ndarray, np.ndarray]:
        xyz = np.asarray(cloud.points)
        xyz = xyz[np.abs(xyz @ normal + plane[3]) <= 0.12]
        cells = np.floor((xyz @ basis) / 0.10).astype(np.int64)
        keys = (cells[:, 0] << 32) | (cells[:, 1] & 0xFFFFFFFF)
        return xyz, keys

    xyz_before, cells_before = crop(before)
    xyz_after, cells_after = crop(after)
    common = np.intersect1d(cells_before, cells_after)
    if len(common) < 10:
        raise ValueError("El plano tiene menos de diez celdas comunes.")

    def measure(xyz: np.ndarray, cells: np.ndarray) -> dict:
        selected = xyz[np.isin(cells, common)]
        centered = selected - selected.mean(axis=0)
        _, axes = np.linalg.eigh(centered.T @ centered)
        residual_mm = (centered @ axes[:, 0]) * 1000
        return {"samples": len(residual_mm), "std_mm": float(residual_mm.std(ddof=1)),
                "p95_absolute_mm": float(np.percentile(abs(residual_mm), 95))}

    return {"shared_cells": len(common), "plane": plane.tolist(),
            "cell_side_m": 0.10, "half_band_m": 0.12,
            "before": measure(xyz_before, cells_before), "tsdf": measure(xyz_after, cells_after)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("historical_output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--voxel-mm", type=float, action="append")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--surface-output", type=Path)
    args = parser.parse_args()
    if args.surface_output and args.voxel_mm and len(args.voxel_mm) != 1:
        parser.error("--surface-output requiere un único tamaño.")
    try:
        settings = TSDFSettings(**load_config(args.config)["tsdf"])
        base_path = args.historical_output / "reporte.json"
        base = json.loads(base_path.read_text(encoding="utf-8"))
        reconstruction = base["reconstruction"]
        if reconstruction.get("tsdf"):
            raise ValueError("La línea base debe contener la nube concatenada anterior.")
        before = o3d.io.read_point_cloud(str(args.historical_output / "nube_global.ply"))
        before_triangles = (base.get("geometry") or {}).get("triangles")
        cases = [settings]
        if args.voxel_mm:
            ratio = settings.sdf_trunc / settings.voxel_length
            cases = [replace(settings, voxel_length=mm/1000, sdf_trunc=ratio*mm/1000)
                     for mm in args.voxel_mm]
        gaps = historical_baseline(args.session, base_path)
        report = {"session": args.session.name, "before_points": len(before.points),
                  "before_triangles_reported": before_triangles, "fixed_poses": True,
                  "input_view_gaps": gaps["pairs"], "runs": []}
        for case in cases:
            surface = fuse_frames(replay_frames(args.session), reconstruction["camera_to_global"],
                                  base["parameters"]["depth"], case)
            report["intrinsics_status"] = surface.metrics["intrinsics_status"]
            run = {"parameters": asdict(case), **surface.metrics}
            run["plane_thickness"] = plane_thickness(before, surface.cloud)
            report["runs"].append(run)
            if args.surface_output:
                args.surface_output.mkdir(parents=True, exist_ok=False)
                reconstruction.update(points=len(surface.cloud.points), tsdf=surface.write(args.surface_output),
                                      intrinsics_status=report["intrinsics_status"])
                base["parameters"]["tsdf"] = asdict(case)
                base["time_s"] = {"integración TSDF": sum(run["integrate_ms_by_frame"]) / 1000,
                                  "extracción TSDF": run["extract_ms"] / 1000}
                write_report(args.surface_output / "reporte.json", base)
            del surface
        payload = json.dumps(report, indent=2, allow_nan=False)
        if args.report:
            args.report.write_text(payload + "\n", encoding="utf-8")
        print(payload)
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(1, f"No se pudo medir TSDF. {error}\n")


if __name__ == "__main__":
    main()
