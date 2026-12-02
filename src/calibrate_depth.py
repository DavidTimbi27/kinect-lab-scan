"""Ajusta y valida un pinhole efectivo en la cuadrícula depth del SDK Kinect v1."""

import argparse
from dataclasses import asdict, replace
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import open3d as o3d
import yaml

from .model import Frame, Intrinsic, clean_depth, finite_pose, load_config
from .reconstruct import finite_xyz, project
from .sources.replay_source import ReplaySource


def sdk_samples(frame: Frame, depth: dict) -> tuple[np.ndarray, np.ndarray]:
    """Extrae píxeles y rayos válidos del mapeo oficial."""
    if frame.sensor != "kinect_v1_sdk_1_8" or frame.xyz_m is None or (
        frame.calibration.get("xyz") != "MapDepthFrameToSkeletonFrame"
    ):
        raise ValueError("Se necesita una captura nueva con XYZ oficiales del SDK y sin override de color.")
    xyz = frame.xyz_m
    valid = (clean_depth(frame.mm, depth) > 0) & finite_xyz(xyz) & (xyz[..., 2] > 0)
    v, u = np.nonzero(valid[::4, ::4])
    v, u = v * 4, u * 4
    points = xyz[v, u].astype(np.float64)
    return np.column_stack((u, v)), points[:, :2] / points[:, 2, None]


def fit_camera(pixels: np.ndarray, rays: np.ndarray, shape: tuple[int, int]) -> Intrinsic:
    """Ajusta u = fx X/Z + cx y v = fy Y/Z + cy con cobertura de imagen."""
    height, width = shape
    if len(pixels) < 100 or np.any(np.ptp(pixels, axis=0) < 0.5 * np.array([width, height])):
        raise ValueError("El ajuste requiere al menos 100 puntos y cobertura del 50 % en cada eje.")
    x, y = (np.linalg.lstsq(np.column_stack((rays[:, axis], np.ones(len(rays)))),
                           pixels[:, axis], rcond=None)[0] for axis in range(2))
    return Intrinsic(width, height, float(x[0]), float(y[0]), float(x[1]), float(y[1]))


def reprojection_errors(camera: Intrinsic, pixels: np.ndarray, rays: np.ndarray) -> np.ndarray:
    """Mide discrepancia del pinhole frente al mapeo del SDK en píxeles."""
    predicted = rays * [camera.fx, camera.fy] + [camera.cx, camera.cy]
    return np.linalg.norm(predicted - pixels, axis=1)


def reference_metrics(frame: Frame, reference: dict, camera: Intrinsic, depth: dict) -> dict:
    """Mide una distancia física y el desfase manual del RGB registrado."""
    height, width = frame.mm.shape
    endpoints = np.asarray(reference["depth_uv"])
    rgb_uv = np.asarray(reference["rgb_uv"], dtype=float)
    length = float(reference["length_mm"])
    if (endpoints.shape != (2, 2) or endpoints.dtype.kind not in "iu" or rgb_uv.shape != (2, 2)
            or not np.isfinite(rgb_uv).all() or not np.isfinite(length) or length <= 0
            or np.any(endpoints < 0) or np.any(endpoints >= [width, height])
            or np.any(rgb_uv < 0) or np.any(rgb_uv >= [width, height])
            or np.array_equal(endpoints[0], endpoints[1])):
        raise ValueError("Cada referencia exige dos píxeles depth distintos, dos RGB y una longitud positiva.")
    u, v = endpoints.T
    z = clean_depth(frame.mm[v, u], depth)
    rgb_u, rgb_v = np.floor(rgb_uv).astype(int).T
    sdk = frame.xyz_m[v, u]
    if (np.any(z == 0) or not finite_xyz(sdk).all() or np.any(sdk[:, 2] <= 0)
            or frame.color_valid is None or not np.all(frame.color_valid[v, u])
            or not np.all(frame.color_valid[rgb_v, rgb_u])):
        raise ValueError("Los puntos de referencia deben tener profundidad y RGB válidos.")
    modeled = camera.unproject(u, v, z.astype(float) / 1000)
    measured = float(np.linalg.norm(modeled[0] - modeled[1]) * 1000)
    sdk_mm = float(np.linalg.norm(sdk[0] - sdk[1]) * 1000)
    return {
        "frame": reference["frame"], "expected_mm": length, "pinhole_mm": measured, "sdk_mm": sdk_mm,
        "pinhole_error_pct": 100 * abs(measured - length) / length,
        "sdk_error_pct": 100 * abs(sdk_mm - length) / length,
        "registered_rgb_offset_px": np.linalg.norm(rgb_uv - endpoints, axis=1).tolist(),
    }


def read_frames(session: Path) -> list[Frame]:
    """Carga los frames en el orden del manifiesto."""
    source = ReplaySource(session)
    frames = []
    while True:
        try:
            frames.append(source.read())
        except StopIteration:
            return frames


def calibrate(frames: list[Frame], references: list[dict], depth: dict,
              max_px: float, max_scale_pct: float, max_rgb_px: float) -> dict:
    """Ajusta con unas vistas y valida proyección, escala y RGB en otras vistas."""
    heldout = {ref["frame"] for ref in references}
    if (len(heldout) < 2 or not all(type(i) is int and 0 <= i < len(frames) for i in heldout)
            or len(heldout) == len(frames)):
        raise ValueError("Anota al menos dos vistas de validación y reserva otra vista para el ajuste.")
    shape = frames[0].mm.shape
    if any(frame.mm.shape != shape for frame in frames):
        raise ValueError("La resolución debe ser constante.")
    samples = [sdk_samples(frame, depth) for frame in frames]
    training = [pair for i, pair in enumerate(samples) if i not in heldout]
    pixels, rays = (np.concatenate(arrays) for arrays in zip(*training))
    camera = fit_camera(pixels, rays, shape)
    errors = []
    views = []
    for i in sorted(heldout):
        uv, xy = samples[i]
        if len(uv) < 100:
            raise ValueError(f"La vista de validación {i} tiene menos de 100 muestras SDK válidas.")
        residual = reprojection_errors(camera, uv, xy)
        errors.append(residual)
        views.append({"frame": i, "points": len(uv), "p95_px": float(np.percentile(residual, 95))})
    p95 = float(np.percentile(np.concatenate(errors), 95))
    measurements = [reference_metrics(frames[ref["frame"]], ref, camera, depth) for ref in references]
    passed = (all(view["p95_px"] <= max_px for view in views) and
              all(max(m["pinhole_error_pct"], m["sdk_error_pct"]) <= max_scale_pct
                  and max(m["registered_rgb_offset_px"]) <= max_rgb_px for m in measurements))
    return {"intrinsic": asdict(camera), "verified": passed, "heldout_p95_px": p95, "views": views,
            "references": measurements,
            "thresholds": {"p95_px": max_px, "scale_pct": max_scale_pct, "rgb_px": max_rgb_px}}


def write_verified(config_path: Path, destination: Path, session: Path, report: dict) -> None:
    """Escribe un YAML nuevo solo si se verificaron la escala y el registro."""
    if not report["verified"]:
        raise ValueError("La validación no pasó. No se generó un YAML verificado.")
    if destination.resolve().parent != config_path.resolve().parent:
        raise ValueError("El YAML nuevo debe quedar junto al original para conservar las rutas relativas.")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    capture = config["capture"]
    if capture.get("color_registration") is not None:
        raise ValueError("Usa un YAML base sin override de registro RGB.")
    capture.update(depth_intrinsic=report["intrinsic"], depth_intrinsic_verified=True,
                   depth_intrinsic_validation={"method": "sdk_xyz_heldout_and_metric_reference",
                                               "session": session.name,
                                               "heldout_p95_px": report["heldout_p95_px"],
                                               "thresholds": report["thresholds"],
                                               "references": report["references"]})
    with destination.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False, allow_unicode=True)


def historical_baseline(session: Path, report_path: Path, candidate: Intrinsic | None = None) -> dict:
    """Mide separación entre vistas sobre celdas comunes de un plano dominante."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    frames = read_frames(session)
    poses = report["reconstruction"]["camera_to_global"]
    if len(frames) != len(poses) or len(frames) < 2:
        raise ValueError("El informe histórico requiere una pose por captura y al menos dos vistas.")
    def transformed_points(camera: Intrinsic | None) -> list[np.ndarray]:
        """Conserva las poses del informe para aislar el efecto del pinhole."""
        points = []
        for frame, pose in zip(frames, poses):
            if camera is not None:
                if frame.mm.shape != (camera.height, camera.width):
                    raise ValueError("La cámara comparada requiere la misma resolución que el histórico.")
                frame = replace(frame, intrinsic=camera)
            cloud = project(frame, report["parameters"]["depth"]).voxel_down_sample(0.025)
            points.append(np.asarray(cloud.transform(finite_pose(pose)).points))
        return points

    points = transformed_points(None)
    combined = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate(points)))
    if len(combined.points) < 3:
        raise ValueError("La sesión contiene muy pocos puntos para estimar un plano.")
    o3d.utility.random.seed(17)
    plane, inliers = combined.segment_plane(0.025, 3, 1000)
    result = {"session": session.name, "plane_inliers": len(inliers),
              "pairs": plane_gaps(points, plane),
              "archived_intrinsic": asdict(frames[0].intrinsic) if frames[0].intrinsic else None,
              "frames_with_sdk_xyz": sum(frame.xyz_m is not None for frame in frames)}
    if candidate is not None:
        result["candidate_same_poses"] = plane_gaps(transformed_points(candidate), plane)
    return result


def plane_gaps(points: list[np.ndarray], plane: np.ndarray) -> list[dict]:
    """Compara medianas de distancia firmada en celdas compartidas."""
    normal = plane[:3]
    axis = np.eye(3)[np.argmin(abs(normal))]
    tangent = np.cross(normal, axis)
    tangent /= np.linalg.norm(tangent)
    basis = np.stack((tangent, np.cross(normal, tangent)), axis=1)
    tables = []
    for xyz in points:
        signed = xyz @ normal + plane[3]
        nearby = abs(signed) <= 0.12
        cells = np.floor((xyz[nearby] @ basis) / 0.10).astype(int)
        groups = {}
        for cell, distance in zip(cells, signed[nearby]):
            groups.setdefault(tuple(cell), []).append(distance)
        tables.append({cell: (np.median(values), np.asarray(values))
                       for cell, values in groups.items() if len(values) >= 3})
    pairs = []
    for i, j in combinations(range(len(tables)), 2):
        shared = tables[i].keys() & tables[j].keys()
        if len(shared) < 10:
            continue
        gap = [1000 * abs(tables[i][cell][0] - tables[j][cell][0]) for cell in shared]
        local_p95 = []
        for table in (tables[i], tables[j]):
            deviations = np.concatenate([abs(table[cell][1] - table[cell][0]) for cell in shared])
            local_p95.append(float(np.percentile(deviations, 95) * 1000))
        pairs.append({"frames": [i, j], "shared_cells": len(shared), "median_gap_mm": float(np.median(gap)),
                      "p95_gap_mm": float(np.percentile(gap, 95)), "within_view_cell_p95_mm": local_p95})
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("session", type=Path)
    fit.add_argument("references", type=Path)
    fit.add_argument("--config", type=Path, default=Path("config.yaml"))
    fit.add_argument("--write-config", type=Path)
    fit.add_argument("--max-p95-px", type=float, default=1)
    fit.add_argument("--max-scale-pct", type=float, default=2)
    fit.add_argument("--max-rgb-px", type=float, default=3)
    historical = commands.add_parser("historical")
    historical.add_argument("session", type=Path)
    historical.add_argument("report", type=Path)
    historical.add_argument("--compare-config", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "historical":
            candidate = None
            if args.compare_config:
                capture = load_config(args.compare_config)["capture"]
                if capture.get("depth_intrinsic_verified") is not True:
                    raise ValueError("--compare-config requiere intrínsecos verificados.")
                candidate = Intrinsic(**capture["depth_intrinsic"])
            print(json.dumps(historical_baseline(args.session, args.report, candidate), indent=2, allow_nan=False))
            return
        thresholds = (args.max_p95_px, args.max_scale_pct, args.max_rgb_px)
        if not all(np.isfinite(value) and value > 0 for value in thresholds):
            raise ValueError("Las tolerancias deben ser finitas y positivas.")
        references = json.loads(args.references.read_text(encoding="utf-8-sig"))
        report = calibrate(read_frames(args.session), references, load_config(args.config)["depth"], *thresholds)
        print(json.dumps(report, indent=2, allow_nan=False))
        if args.write_config:
            write_verified(args.config, args.write_config, args.session, report)
        if not report["verified"]:
            raise SystemExit(2)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"No se pudo validar la calibración. {error}\n")


if __name__ == "__main__":
    main()
