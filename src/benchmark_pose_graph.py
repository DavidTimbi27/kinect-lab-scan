"""Reevalúa poses archivadas con pares y una región espacial de validación."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from .calibrate_depth import historical_baseline
from .model import calibration_status, finite_pose, load_config
from .pose_graph import REG, add_edges, components, optimize, refine_edge, rotation_degrees
from .reconstruct import prepare, project, write_metrics
from .tsdf import replay_frames


def world_points(cloud: o3d.geometry.PointCloud, pose: np.ndarray) -> np.ndarray:
    xyz = np.asarray(cloud.points)
    return xyz @ pose[:3, :3].T + pose[:3, 3]


def validation_region(points: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
    """Fija plano y franja reservada antes de ajustar ninguna arista."""
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate(points)))
    o3d.utility.random.seed(17)
    plane, inliers = cloud.segment_plane(0.025, 3, 1000)
    normal = plane[:3]
    tangent = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
    tangent /= np.linalg.norm(tangent)
    basis = np.stack((tangent, np.cross(normal, tangent)), axis=1)
    cutoff = float(np.percentile(np.asarray(cloud.points)[inliers] @ tangent, 65))
    return plane, basis, cutoff


def plane_std(points: list[np.ndarray]) -> dict:
    """Ajusta la región reservada por mínimos cuadrados ortogonales."""
    xyz = np.concatenate(points)
    if len(xyz) < 3:
        raise ValueError("La región reservada no contiene suficientes muestras.")
    centered = xyz - xyz.mean(axis=0)
    _, basis = np.linalg.eigh(centered.T @ centered)
    return {"samples": len(xyz), "std_mm": float((centered @ basis[:, 0]).std(ddof=1) * 1000)}


def cell_table(xyz: np.ndarray, plane: np.ndarray, basis: np.ndarray) -> dict:
    """Agrupa las distancias firmadas en celdas tangenciales de 10 cm."""
    signed = xyz @ plane[:3] + plane[3]
    near = abs(signed) <= 0.12
    cells = np.floor((xyz[near] @ basis) / 0.10).astype(int)
    groups = {}
    for cell, distance in zip(cells, signed[near]):
        groups.setdefault(tuple(cell), []).append(distance)
    return {cell: float(np.median(values)) for cell, values in groups.items() if len(values) >= 3}


def compare_pair(pair: tuple[int, int], before: list[dict], after: list[dict]) -> dict:
    """Compara el mismo soporte observado en las dos soluciones."""
    i, j = pair
    shared = before[i].keys() & before[j].keys() & after[i].keys() & after[j].keys()
    result = {"matched_cells": len(shared)}
    for label, tables in (("before", before), ("after", after)):
        available = tables[i].keys() & tables[j].keys()
        result[f"{label}_cells_total"] = len(available)
        result[label] = None
        if len(shared) >= 10:
            gaps = [abs(tables[i][k] - tables[j][k]) * 1000 for k in shared]
            result[label] = {"median_mm": float(np.median(gaps)), "p95_mm": float(np.percentile(gaps, 95))}
    return result


def closure_error(pair: tuple[int, int], clouds: list, initial: list, final: list, settings: dict) -> dict:
    """Contrasta la trayectoria con ICP independiente en una arista reservada."""
    i, j = pair
    start = np.linalg.inv(initial[j]) @ initial[i]
    # Un cierre de validación mide el desacuerdo; jamás participa en el grafo.
    quality_floor = settings["min_fitness"]
    diagnostic = {**settings, "loop_fitness": quality_floor}
    edge, info = refine_edge(clouds[i], clouds[j], start, diagnostic, loop=True)
    result = {"frames": [i, j], "diagnostic_min_fitness": quality_floor, "independent_icp": edge}
    if info is None:
        return result
    observed = np.asarray(edge["source_to_target"])
    for label, poses in (("before", initial), ("after", final)):
        expected = np.linalg.inv(poses[j]) @ poses[i]
        delta = expected @ np.linalg.inv(observed)
        result[label] = {"translation_mm": float(np.linalg.norm(delta[:3, 3]) * 1000),
                         "rotation_deg": rotation_degrees(delta)}
    return result


def benchmark(session: Path, historical: Path, settings: dict,
              reserved: set[tuple[int, int]], closure: tuple[int, int] | None) -> tuple[dict, list, object]:
    """Registra el conjunto de entrenamiento y evalúa con las mismas muestras."""
    old = json.loads(historical.read_text(encoding="utf-8"))
    manifest = json.loads((session / "metadata.json").read_text(encoding="utf-8"))["frames"]
    poses = [finite_pose(value) for value in old["reconstruction"]["camera_to_global"]]
    frames = list(replay_frames(session))
    if any(j >= len(frames) for _, j in reserved):
        raise ValueError("Un par reservado queda fuera del manifiesto.")
    depth = old["parameters"]["depth"]
    projected = [project(frame, depth).voxel_down_sample(0.025) for frame in frames]
    before_points = [world_points(cloud, pose) for cloud, pose in zip(projected, poses, strict=True)]
    plane, basis, cutoff = validation_region(before_points)
    holdout = [(abs(xyz @ plane[:3] + plane[3]) <= 0.12) & (xyz @ basis[:, 0] >= cutoff)
               for xyz in before_points]
    filtered = [prepare(frame, depth, settings["voxel_m"], False).cloud for frame in frames]
    training = []
    for cloud, pose in zip(filtered, poses, strict=True):
        xyz = world_points(cloud, pose)
        exclude = (abs(xyz @ plane[:3] + plane[3]) <= 0.21) & (xyz @ basis[:, 0] >= cutoff - 0.09)
        training.append(cloud.select_by_index(np.flatnonzero(~exclude).tolist()))
    odometry = {(i-1, i) for i in range(1, len(frames)) if
                manifest[i-1].get("source_session") == manifest[i].get("source_session")}
    graph = REG.PoseGraph()
    for pose in poses:
        graph.nodes.append(REG.PoseGraphNode(pose))
    audited = []
    add_edges(graph, training, settings, audited, odometry=odometry, reserved=reserved)
    graph = optimize(graph, audited, settings)
    updated = [finite_pose(node.pose) for node in graph.nodes]
    after_points = [world_points(cloud, pose) for cloud, pose in zip(projected, updated, strict=True)]
    reference_gaps = {tuple(row["frames"]): row for row in historical_baseline(session, historical)["pairs"]}
    tables_before = [cell_table(xyz, plane, basis) for xyz in before_points]
    tables_after = [cell_table(xyz, plane, basis) for xyz in after_points]
    gaps = []
    for pair in combinations(range(len(frames)), 2):
        comparison = compare_pair(pair, tables_before, tables_after)
        if pair in reference_gaps or max(comparison["before_cells_total"], comparison["after_cells_total"]) >= 10:
            legacy = reference_gaps.get(pair)
            gaps.append({"frames": list(pair), "reserved_edge": pair in reserved,
                         "b1": legacy, "b1_above_20_mm": legacy is not None and legacy["median_gap_mm"] > 20,
                         **comparison})
    status = "verificados" if all(calibration_status(frame) == "verificados" for frame in frames) else "provisionales"
    for edge in audited:
        edge["intrinsics_status"] = status
    report = {
        "session": session.name, "captures": len(frames), "intrinsics_status": status,
        "settings": settings, "reserved_edges": sorted(reserved), "edges": len(audited),
        "accepted_edges": sum(row["accepted"] for row in audited),
        "accepted_loops": sum(row["accepted"] and row["loop"] for row in audited),
        "pruned_edges": sum(row["reason"] == "podada_line_process" for row in audited),
        "edge_rejection_counts": dict(Counter(row["reason"] for row in audited if not row["accepted"])),
        "components": components(len(frames), list(graph.edges)),
        "training_points_per_view": [len(cloud.points) for cloud in training],
        "reserved_plane": {"equation": plane.tolist(), "half_band_m": 0.12,
                           "cutoff_m": cutoff, "tangent": basis[:, 0].tolist(),
                           "train_excluded_half_band_m": 0.21, "train_excluded_cutoff_margin_m": 0.09,
                           "samples_per_view": [int(mask.sum()) for mask in holdout],
                           "before": plane_std([xyz[mask] for xyz, mask in zip(before_points, holdout)]),
                           "after": plane_std([xyz[mask] for xyz, mask in zip(after_points, holdout)])},
        "pair_gaps": gaps, "camera_to_global": [pose.tolist() for pose in updated],
    }
    if closure is not None:
        report["closure"] = closure_error(closure, filtered, poses, updated, settings)
        last = len(frames) - 1
        endpoint = REG.evaluate_registration(filtered[0], filtered[last], settings["icp_m"],
                                             np.linalg.inv(poses[last]) @ poses[0])
        report["first_last_initial_overlap"] = {"frames": [0, last], "fitness": float(endpoint.fitness),
                                                "correspondences": len(endpoint.correspondence_set)}
    return report, audited, graph


def parse_pair(value: str) -> tuple[int, int]:
    try:
        a, b = map(int, value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Usa índices separados por una coma.") from error
    if not 0 <= a < b:
        raise argparse.ArgumentTypeError("Usa dos índices crecientes y no negativos.")
    return a, b


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("historical_report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--reserve", type=parse_pair, action="append", default=[])
    parser.add_argument("--closure", type=parse_pair)
    args = parser.parse_args()
    try:
        settings = load_config(args.config)["registration"]
        reserved = set(args.reserve)
        if args.closure:
            reserved.add(args.closure)
        report, audited, graph = benchmark(args.session, args.historical_report, settings, reserved, args.closure)
        write_metrics(args.output, audited)
        pending = args.output / "pose_graph.pending.json"
        o3d.io.write_pose_graph(str(pending), graph)
        if not pending.is_file() or not pending.stat().st_size:
            raise OSError("No se pudo guardar el grafo.")
        pending.replace(args.output / "pose_graph.json")
        path = args.output / "benchmark_pose_graph.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(path)
    except (OSError, KeyError, IndexError, ValueError, RuntimeError) as error:
        parser.exit(1, f"No se pudo medir el grafo. {error}\n")


if __name__ == "__main__":
    main()
