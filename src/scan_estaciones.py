"""Captura vertical por estaciones y reconstrucción jerárquica RGB-D."""

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
import logging
from pathlib import Path
from time import perf_counter
from typing import Callable, Protocol

import numpy as np
import open3d as o3d

from .__main__ import session_name, write_report
from .benchmark_pose_graph import plane_std, validation_region, world_points
from .capture import CaptureArchive
from .model import Frame, calibration_status, finite_pose, load_config
from .pose_graph import REG, add_edges, components, optimize, refine_edge, rotation_degrees
from .reconstruct import View, prepare, project, register_pair, write_metrics
from .sources.kinect_source import KinectSource
from .tsdf import TSDFSettings, fuse_frames, replay_frames
from .web_viewer import export_web

LOG = logging.getLogger(__name__)


class StationSource(Protocol):
    def begin_station(self) -> None: ...
    def read(self) -> Frame: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class ScanOptions:
    yaw_step: float
    tilts: tuple[int, ...]
    pairs: int
    settle_s: float

    def __post_init__(self) -> None:
        if (not self.tilts or self.tilts != tuple(sorted(set(self.tilts)))
                or self.tilts[0] <= -27 or self.tilts[-1] > 27):
            raise ValueError("Usa tilts únicos y ascendentes de −26° a +27° para preposicionar por debajo.")
        if not np.isfinite(self.yaw_step) or not 0 < self.yaw_step < 360:
            raise ValueError("El paso yaw debe ser mayor que 0° y menor que 360°.")
        if self.pairs < 1 or not np.isfinite(self.settle_s) or not 0 <= self.settle_s <= 120:
            raise ValueError("Usa al menos un par y asentamiento entre 0 y 120 segundos.")


def capture_stations(source: StationSource, directory: Path, depth: dict, options: ScanOptions,
                     prompt: Callable[[str], str] = input) -> None:
    """Adquiere un lote por tilt y espera la autorización para mover la estación."""
    try:
        archive = CaptureArchive(directory, depth)
        station = 0
        closing = False
        while True:
            source.begin_station()
            yaw = 0.0 if closing else station * options.yaw_step
            for tilt in options.tilts:
                try:
                    frames = [source.read() for _ in range(options.pairs)]
                except StopIteration as error:
                    raise RuntimeError("El Kinect terminó antes de completar el lote de la estación.") from error
                readings = [int(frame.calibration["tilt_actual_deg"]) for frame in frames]
                if any(frame.calibration["tilt_requested_deg"] != tilt for frame in frames):
                    raise RuntimeError("El puente entregó pares para otro tilt.")
                actual = readings[0]
                if any(abs(tilt - reading) > 2 for reading in readings):
                    LOG.warning("Estación %d: tilt solicitado %d°, real %s°.", station, tilt, readings)
                if not archive.save(frames, station_index=station, yaw_nominal_deg=yaw,
                                    tilt_requested_deg=tilt, tilt_actual_deg=actual, closure_station=closing):
                    LOG.warning("Estación %d: se omitió el tilt %d° sin profundidad válida.", station, tilt)
            if closing:
                print(f"Estación de cierre {station} completada.")
                break
            message = (f"Estación {station} completada. Gira el sensor {options.yaw_step:g}° "
                       "(sentido antihorario) y pulsa Enter para continuar; escribe 'cerrar' para repetir "
                       "la estación 0 como cierre de lazo; escribe 'fin' para terminar")
            while True:
                try:
                    decision = prompt(message + "\n").strip().lower()
                except EOFError:
                    decision = "fin"
                if decision in {"", "cerrar", "fin"}:
                    break
            if decision == "fin":
                break
            closing = decision == "cerrar"
            if closing:
                prompt("Vuelve a la posición y orientación de la estación 0 y pulsa Enter cuando esté fija.\n")
            station += 1
        if not archive.entries:
            raise ValueError("La sesión no contiene capturas válidas.")
    finally:
        source.close()


def rotation(axis: str, degrees: float) -> np.ndarray:
    """Construye la pose alrededor de X (tilt) o Y (yaw) de cámara RGB-D."""
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    pose = np.eye(4)
    pose[:3, :3] = ([[1, 0, 0], [0, c, -s], [0, s, c]] if axis == "x"
                    else [[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return pose


def new_graph(poses: list[np.ndarray]) -> REG.PoseGraph:
    graph = REG.PoseGraph()
    for pose in poses:
        graph.nodes.append(REG.PoseGraphNode(pose))
    return graph


def pose_delta(actual: np.ndarray, prior: np.ndarray) -> dict:
    delta = actual @ np.linalg.inv(prior)
    return {"translation_m": float(np.linalg.norm(delta[:3, 3])), "rotation_deg": rotation_degrees(delta)}


def mark_departures(records: list[dict], seeds: list[np.ndarray], limits: dict) -> None:
    for edge in records:
        if edge.get("source_to_target") is not None:
            i, j = edge["source"], edge["target"]
            prior = np.linalg.inv(seeds[j]) @ seeds[i]
            deviation = pose_delta(np.asarray(edge["source_to_target"]), prior)
            edge["nominal_departure"] = deviation
            edge["exceeds_nominal_threshold"] = (deviation["translation_m"] > limits["warn_translation_m"]
                                                 or deviation["rotation_deg"] > limits["warn_rotation_deg"])


def fallback_neighbors(graph: REG.PoseGraph, clouds: list, seeds: list, edges: list,
                       settings: dict, adjacent: set[tuple[int, int]]) -> None:
    """Intenta FPFH+RANSAC únicamente donde falló la inicialización vecina."""
    features = {}
    voxel = settings["voxel_m"]
    for edge in edges:
        i, j = edge["source"], edge["target"]
        if edge["accepted"] or (i, j) not in adjacent or min(len(clouds[i].points), len(clouds[j].points)) < 50:
            continue
        edge["initial_attempt"] = {key: edge.get(key) for key in ("reason", "fitness", "inlier_rmse_m", "source_to_target")}
        try:
            for index in (i, j):
                if index not in features:
                    features[index] = REG.compute_fpfh_feature(
                        clouds[index], o3d.geometry.KDTreeSearchParamHybrid(radius=6*voxel, max_nn=100))
            prior = np.linalg.inv(seeds[j]) @ seeds[i]
            coarse = register_pair(View(None, None, clouds[i], features[i]),
                                   View(None, None, clouds[j], features[j]), settings, "fpfh", prior)
            refined, information = refine_edge(clouds[i], clouds[j], finite_pose(coarse.transformation), settings, False)
        except (ValueError, RuntimeError) as error:
            edge["fallback"] = {"method": "fpfh_ransac", "reason": str(error)}
            continue
        edge["fallback"] = {"method": "fpfh_ransac", "reason": refined["reason"]}
        edge.update(refined)
        if information is not None:
            graph.edges.append(REG.PoseGraphEdge(i, j, np.asarray(refined["source_to_target"]),
                                                  information, uncertain=edge["uncertain"]))


def fit_station_graph(clouds: list, seeds: list, settings: dict, adjacent: set,
                      limits: dict, *, fallback: bool = False) -> tuple[REG.PoseGraph, list]:
    graph = new_graph(seeds)
    records: list[dict] = []
    add_edges(graph, clouds, settings, records, odometry=adjacent)
    if fallback:
        fallback_neighbors(graph, clouds, seeds, records, settings, adjacent)
    mark_departures(records, seeds, limits)
    return optimize(graph, records, settings), records


def largest_component(graph: REG.PoseGraph) -> tuple[list[int], list[list[int]]]:
    groups = components(len(graph.nodes), list(graph.edges))
    return max(groups, key=lambda group: (len(group), -group[0])), groups


def reserved_score(clouds: list, indices: list[int], nominal: list, final: dict,
                   masks: list) -> dict:
    before, after = [], []
    for i in indices:
        before.append(world_points(clouds[i], nominal[i])[masks[i]])
        after.append(world_points(clouds[i], final[i])[masks[i]])
    count = sum(len(xyz) for xyz in before)
    return ({"samples": count, "before": plane_std(before), "after": plane_std(after)}
            if count >= 3 else {"samples": count, "reason": "muestras_insuficientes"})


def separation(clouds: list, station_indices: list[list[int]], final: dict, graph_groups: list) -> list:
    """Mide distancia bidireccional en la región cercana y declara el soporte."""
    xyz = []
    for group in station_indices:
        points = [world_points(clouds[i], final[i]) for i in group if i in final]
        xyz.append(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate(points)))
                   .voxel_down_sample(0.025) if points else None)
    pairs = []
    for i in range(len(xyz)-1):
        a, b = xyz[i:i+2]
        row = {"stations": [i, i+1], "samples": 0, "reason": "estaciones_sin_componente_comun"}
        if a is not None and b is not None and any(i in group and i+1 in group for group in graph_groups):
            both = np.r_[np.asarray(a.compute_point_cloud_distance(b)), np.asarray(b.compute_point_cloud_distance(a))]
            close = both[both <= 0.15]
            row.update(samples=len(close), candidates=len(both), max_distance_m=0.15)
            if len(close):
                row.update(reason="solapamiento_medido", median_mm=float(np.median(close)*1000),
                           p95_mm=float(np.percentile(close, 95)*1000))
            else:
                row["reason"] = "sin_vecinos_en_rango"
        pairs.append(row)
    return pairs


def reconstruct_stations(session: Path, output: Path, config: dict) -> dict:
    """Registra tilts, registra estaciones y aporta vistas conectadas al TSDF."""
    start = perf_counter()
    manifest = json.loads((session / "metadata.json").read_text(encoding="utf-8"))["frames"]
    frames = list(replay_frames(session))
    if not frames or len(frames) != len(manifest):
        raise ValueError("El manifiesto de estaciones está vacío o incompleto.")
    settings, depth = config["registration"], config["depth"]
    limits = {**{"warn_translation_m": 0.15, "warn_rotation_deg": 10}, **config.get("stations", {})}
    if any(not np.isfinite(limits[key]) or limits[key] < 0 for key in ("warn_translation_m", "warn_rotation_deg")):
        raise ValueError("Los umbrales de desvío de estación deben ser finitos y no negativos.")
    stations = sorted({entry["station_index"] for entry in manifest})
    station_indices = [[i for i, entry in enumerate(manifest) if entry["station_index"] == station]
                       for station in stations]
    pitches = [rotation("x", entry["tilt_actual_deg"]) for entry in manifest]
    yaws = [rotation("y", -manifest[group[0]]["yaw_nominal_deg"]) for group in station_indices]
    nominal = [np.eye(4) for _ in frames]
    for yaw, group in zip(yaws, station_indices):
        for i in group:
            nominal[i] = yaw @ pitches[i]
    clouds = [project(frame, depth).voxel_down_sample(0.025) for frame in frames]
    initial_points = [world_points(cloud, pose) for cloud, pose in zip(clouds, nominal)]
    plane, basis, cutoff = validation_region(initial_points)
    training, heldout = [], []
    for frame, pose, xyz in zip(frames, nominal, initial_points):
        heldout.append((np.abs(xyz @ plane[:3] + plane[3]) <= 0.12) & (xyz @ basis[:, 0] >= cutoff))
        view = prepare(frame, depth, settings["voxel_m"], False).cloud
        points = world_points(view, pose)
        excluded = (np.abs(points @ plane[:3] + plane[3]) <= 0.21) & (points @ basis[:, 0] >= cutoff - 0.09)
        training.append(view.select_by_index(np.flatnonzero(~excluded).tolist()))
    station_clouds, local_poses, local_audit, local_groups = [], {}, [], []
    for station, group in zip(stations, station_indices):
        adjacent = {(j-1, j) for j in range(1, len(group))}
        local, rows = fit_station_graph([training[i] for i in group], [pitches[i] for i in group],
                                        settings, adjacent, limits)
        selected, groups = largest_component(local)
        local_groups.append({"station": station, "components": [[group[j] for j in component] for component in groups]})
        merged = o3d.geometry.PointCloud()
        for j in selected:
            i = group[j]
            local_poses[i] = finite_pose(local.nodes[j].pose)
            cloud = o3d.geometry.PointCloud(training[i])
            merged += cloud.transform(local_poses[i])
        station_clouds.append(merged.voxel_down_sample(settings["voxel_m"]))
        for row in rows:
            local_audit.append({**row, "level": "tilt", "station": station,
                                "source": group[row["source"]], "target": group[row["target"]]})
    closing = next((j for j, group in enumerate(station_indices) if manifest[group[0]]["closure_station"]), None)
    neighbors = {(j-1, j) for j in range(1, len(stations))
                 if j != closing and stations[j] == stations[j-1] + 1}
    graph, station_audit = fit_station_graph(station_clouds, yaws, settings, neighbors, limits, fallback=True)
    selected_stations, groups = largest_component(graph)
    solved = {i: finite_pose(graph.nodes[station].pose @ local_poses[i])
              for station, indices in enumerate(station_indices) for i in indices if i in local_poses}
    selected = sorted(i for station in selected_stations for i in station_indices[station] if i in solved)
    status = "verificados" if all(calibration_status(frame) == "verificados" for frame in frames) else "provisionales"
    for row in station_audit:
        row.update(level="station", source=stations[row["source"]], target=stations[row["target"]])
    audit = local_audit + station_audit
    for row in audit:
        row["intrinsics_status"] = status
    write_metrics(output, audit)
    closure = None
    if closing is not None:
        closure = {"stations": [0, stations[closing]], "connected": (
            stations[0] == 0 and closing != 0 and any(0 in group and closing in group for group in groups))}
        if closure["connected"]:
            closure.update(pose_delta(graph.nodes[closing].pose, graph.nodes[0].pose))
            direct = next(row for row in station_audit if (row["source"], row["target"]) == (stations[0], stations[closing]))
            closure["direct_edge_accepted"] = direct["accepted"]
            if direct["accepted"]:
                expected = np.linalg.inv(graph.nodes[closing].pose) @ graph.nodes[0].pose
                closure["graph_residual_to_icp"] = pose_delta(expected, np.asarray(direct["source_to_target"]))
        else:
            closure.update(reason="estaciones_sin_componente_comun", translation_m=None, rotation_deg=None)
    differences = separation(clouds, station_indices, solved, groups)
    for row in differences:
        row["stations"] = [stations[j] for j in row["stations"]]
    summary = {"intrinsics_status": status, "component_count": len(groups),
               "components": [[stations[j] for j in group] for group in groups],
               "stations_integrated": [stations[j] for j in selected_stations],
               "tilt_components": local_groups, "closure": closure, "neighbors": differences,
               "reserved_plane": reserved_score(clouds, selected, nominal, solved, heldout),
               "excluded_captures": sorted(set(range(len(frames))) - set(selected))}
    (output / "estaciones.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    o3d.io.write_pose_graph(str(output / "pose_graph.json"), graph)
    poses = [solved[i].tolist() for i in selected]
    surface = fuse_frames((frames[i] for i in selected), poses, depth, TSDFSettings(**config["tsdf"]))
    tsdf = surface.write(output)
    report = {"session": session.name, "time_s": {"reconstrucción por estaciones": perf_counter()-start},
              "parameters": {"depth": depth, "registration": settings, "stations": limits, "tsdf": config["tsdf"]},
              "station_scan": summary, "reconstruction": {
                  "captures": len(selected), "capture_indices": selected, "method": "ICP jerárquico por estaciones",
                  "intrinsics_status": status, "points": tsdf["points"], "pairs": audit,
                  "camera_to_global": poses, "tsdf": tsdf}}
    write_report(output / "reporte.json", report)
    return report


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--sesion")
    cli.add_argument("--replay", metavar="SESION")
    cli.add_argument("--config", type=Path, default=Path("config.yaml"))
    cli.add_argument("--yaw-paso", type=float, default=15)
    cli.add_argument("--tilts", type=int, nargs="+", default=[-15, 0, 15])
    cli.add_argument("--pares", type=int, default=5)
    cli.add_argument("--asentamiento", type=float, default=3)
    args = cli.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        config = load_config(args.config.resolve())
        name = session_name(args.replay or args.sesion or datetime.now().strftime("estaciones_%Y%m%d_%H%M%S"))
        session, output = (config["paths"][key] / name for key in ("raw", "output"))
        if not args.replay:
            options = ScanOptions(args.yaw_paso, tuple(sorted(args.tilts)), args.pares, args.asentamiento)
            print(f"Sesión {name}. Mantén quieto el Kinect durante cada estación.", flush=True)
            source = KinectSource(config["capture"], station_tilts=options.tilts,
                                  pairs=options.pairs, settle_s=options.settle_s)
            capture_stations(source, session, config["depth"], options)
        reconstruct_stations(session, output, config)
        print(export_web(session, output))
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        cli.exit(1, f"No se pudo completar la sesión de estaciones. {error}\n")
    except KeyboardInterrupt:
        cli.exit(130, "Captura interrumpida. Las vistas guardadas se pueden reproducir con --replay.\n")


if __name__ == "__main__":
    main()
