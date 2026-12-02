"""Fusión volumétrica RGB8 a partir de poses aceptadas."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterable

import numpy as np
import open3d as o3d
import psutil

from .model import Frame, calibration_status, clean_depth, finite_pose
from .reconstruct import intrinsic, sdk_valid, write_cloud
from .sources.replay_source import ReplaySource

INTEGRATION = o3d.pipelines.integration


@dataclass(frozen=True)
class TSDFSettings:
    """Longitudes en metros y unidades de profundidad por metro."""

    voxel_length: float
    sdf_trunc: float
    depth_trunc: float
    depth_scale: float

    def __post_init__(self) -> None:
        values = (self.voxel_length, self.sdf_trunc, self.depth_trunc, self.depth_scale)
        if not all(np.isfinite(value) and value > 0 for value in values):
            raise ValueError("Los parámetros TSDF deben ser finitos y positivos.")
        if not self.voxel_length < self.sdf_trunc < self.depth_trunc:
            raise ValueError("TSDF requiere voxel_length < sdf_trunc < depth_trunc.")
        if self.depth_scale != 1000:
            raise ValueError("La profundidad del manifiesto está en mm y requiere depth_scale: 1000.")


def integrate_frame(volume: INTEGRATION.ScalableTSDFVolume, frame: Frame,
                    camera_to_world: np.ndarray, depth: dict, settings: TSDFSettings) -> float:
    """Integra en metros y devuelve el tiempo de la llamada nativa en ms."""
    camera = intrinsic(frame)
    pose = finite_pose(camera_to_world)
    try:
        world_to_camera = np.linalg.inv(pose)
    except np.linalg.LinAlgError as error:
        raise ValueError("La pose de integración no es invertible.") from error
    mm = clean_depth(frame.mm, depth)
    if frame.xyz_m is not None:
        mm[~sdk_valid(frame)] = 0
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(np.ascontiguousarray(frame.rgb)), o3d.geometry.Image(mm),
        depth_scale=settings.depth_scale, depth_trunc=settings.depth_trunc,
        convert_rgb_to_intensity=False,
    )
    start = perf_counter()
    volume.integrate(rgbd, camera, finite_pose(world_to_camera))
    return (perf_counter() - start) * 1000


@dataclass
class FusedSurface:
    """Superficie extraída y métricas de la misma integración."""

    cloud: o3d.geometry.PointCloud
    mesh: o3d.geometry.TriangleMesh
    metrics: dict

    def write(self, output: Path) -> dict:
        """Guarda la nube canónica y su malla en el mismo marco global."""
        write_cloud(self.cloud, output, "nube_global")
        if not o3d.io.write_triangle_mesh(str(output / "malla_tsdf.ply"), self.mesh):
            raise OSError("No se pudo escribir la malla TSDF.")
        return {**self.metrics, "cloud_file": "nube_global.ply", "mesh_file": "malla_tsdf.ply"}


def fuse_frames(frames: Iterable[Frame], poses: list, depth: dict,
                settings: TSDFSettings) -> FusedSurface:
    """Integra exactamente una captura por pose y extrae nube y malla RGB8."""
    process = psutil.Process()
    rss_before = process.memory_info().rss
    rss_samples = [rss_before]
    volume = INTEGRATION.ScalableTSDFVolume(settings.voxel_length, settings.sdf_trunc,
                                            INTEGRATION.TSDFVolumeColorType.RGB8)
    timings = []
    statuses = []
    try:
        for frame, pose in zip(frames, poses, strict=True):
            if frame.intrinsic is None:
                raise ValueError("TSDF requiere intrínsecos en el manifiesto. Captura de nuevo o calibra la unidad.")
            timings.append(integrate_frame(volume, frame, pose, depth, settings))
            statuses.append(calibration_status(frame))
            rss_samples.append(process.memory_info().rss)
    except ValueError as error:
        raise ValueError(f"Integración TSDF, captura {len(timings)}: {error}") from error
    if not timings:
        raise ValueError("TSDF requiere al menos una captura con pose aceptada.")
    start = perf_counter()
    cloud = volume.extract_point_cloud().remove_non_finite_points()
    rss_samples.append(process.memory_info().rss)
    mesh = volume.extract_triangle_mesh()
    if not cloud.has_points() or not mesh.has_triangles():
        raise ValueError("TSDF no produjo una superficie. Revisa la cobertura y el rango de profundidad.")
    mesh.compute_vertex_normals()
    rss_samples.append(process.memory_info().rss)
    return FusedSurface(cloud, mesh, {
        "intrinsics_status": "verificados" if all(s == "verificados" for s in statuses) else "provisionales",
        "intrinsics_by_frame": statuses,
        "integrate_ms_by_frame": timings,
        "integrate_ms_median": float(np.median(timings)),
        "extract_ms": (perf_counter() - start) * 1000,
        "process_rss_baseline_mib": rss_before / 2**20,
        "process_rss_sampled_max_mib": max(rss_samples) / 2**20,
        "process_rss_sampled_increase_mib": (max(rss_samples) - rss_before) / 2**20,
        "points": len(cloud.points), "triangles": len(mesh.triangles),
    })


def replay_frames(session: Path) -> Iterable[Frame]:
    """Recorre el manifiesto sin cargar toda la sesión en memoria."""
    source = ReplaySource(session)
    while True:
        try:
            yield source.read()
        except StopIteration:
            return
