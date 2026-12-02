"""Captura interactiva y almacenamiento incremental."""
from dataclasses import replace
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from .model import Frame, Source, clean_depth, frame_metadata
from .depth_filters import spatial_depth, temporal_index

LOG = logging.getLogger(__name__)


def average_at_pose(frames: list[Frame], depth: dict, *, spatial: bool = True) -> Frame:
    """Filtra por mediana y conserva profundidad, XYZ y RGB de la misma muestra."""
    first = frames[0]
    if any(frame.intrinsic != first.intrinsic for frame in frames):
        raise ValueError("Cambiaron los intrínsecos durante el promedio.")
    if any((frame.xyz_m is None) != (first.xyz_m is None) or
           (frame.color_valid is None) != (first.color_valid is None) for frame in frames):
        raise ValueError("Cambió el formato RGB-D entre muestras de la misma posición.")
    samples = np.stack([clean_depth(frame.mm, depth) for frame in frames])
    best = temporal_index(samples, depth.get("temporal_reject_mm", 60))
    rows, cols = np.ogrid[:first.mm.shape[0], :first.mm.shape[1]]
    indices = (np.maximum(best, 0), rows, cols)
    mm = np.where(best >= 0, samples[indices], 0)
    calibration = first.calibration
    if spatial and (depth.get("spatial_median_mm", 0) or depth.get("edge_gradient_mm", 0)):
        mm = spatial_depth(mm, depth.get("spatial_median_mm", 0), depth.get("edge_gradient_mm", 0))
        calibration = {**calibration, "depth_filter": {
            key: depth.get(key, 0) for key in ("spatial_median_mm", "edge_gradient_mm")
        }}
    rgb = np.stack([frame.rgb for frame in frames])[indices]
    xyz = None
    color_valid = None
    if first.xyz_m is not None:
        xyz = np.stack([frame.xyz_m for frame in frames])[indices]
        xyz[mm == 0] = 0
    if first.color_valid is not None:
        color_valid = np.stack([frame.color_valid for frame in frames])[indices] & (mm > 0)
    return replace(first, mm=mm, rgb=rgb, xyz_m=xyz, color_valid=color_valid, calibration=calibration)


def preview(frame: Frame, depth: dict) -> int:
    """Muestra color y profundidad y devuelve la tecla pulsada."""
    mm = clean_depth(frame.mm, depth)
    span = max(1, depth["max_mm"] - depth["min_mm"])
    scaled = np.clip((mm.astype(float)-depth["min_mm"])*255/span, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    color[mm == 0] = 0
    cv2.imshow("Kinect | S guardar | Q salir", np.hstack((frame.rgb[..., ::-1], color)))
    return cv2.waitKey(1) & 255


class CaptureArchive:
    """Guarda una captura por pose y publica el manifiesto tras cada escritura."""

    def __init__(self, directory: Path, depth: dict) -> None:
        directory.mkdir(parents=True, exist_ok=False)
        self.directory = directory
        self.depth = depth
        self.entries: list[dict] = []
        self.provisional = None

    def save(self, frames: list[Frame], **metadata: object) -> bool:
        """Filtra las parejas, conserva la calibración y registra la pose capturada."""
        first = frames[0]
        frame = average_at_pose(frames, self.depth, spatial=first.sensor == "kinect_v1_sdk_1_8"
                                and first.calibration.get("depth_filter") is None)
        if not np.any(frame.mm):
            LOG.warning("Captura vacía. Apunta a superficies dentro del rango útil.")
            return False
        if frame.intrinsic is None and frame.calibration.get("xyz") == "MapDepthFrameToSkeletonFrame":
            from .calibrate_depth import fit_camera, reprojection_errors, sdk_samples

            try:
                pixels, rays = sdk_samples(frame, self.depth)
                candidate = self.provisional or fit_camera(pixels, rays, frame.mm.shape)
                if len(pixels) < 100 or np.percentile(reprojection_errors(candidate, pixels, rays), 95) > 1:
                    raise ValueError("El pinhole provisional no reproduce la cuadrícula del SDK.")
            except ValueError as error:
                LOG.warning("Captura sin pinhole provisional: %s", error)
            else:
                self.provisional = candidate
                frame = replace(frame, intrinsic=candidate, calibration={
                    **frame.calibration, "depth_intrinsic_source": "sdk_xyz_fit",
                    "depth_intrinsic_verified": False,
                })
        index = len(self.entries)
        rgb_name, depth_name = f"rgb_{index:04d}.png", f"depth_{index:04d}.npy"
        success, encoded = cv2.imencode(".png", frame.rgb[..., ::-1])
        if not success:
            raise OSError("No se pudo codificar el PNG RGB.")
        encoded.tofile(self.directory / rgb_name)
        np.save(self.directory / depth_name, frame.mm, allow_pickle=False)
        entry = dict(index=index, rgb=rgb_name, depth=depth_name, averaged_frames=len(frames),
                     **frame_metadata(frame), **metadata)
        for key in ("xyz_m", "color_valid"):
            array = getattr(frame, key)
            if array is not None:
                entry[key] = f"{key}_{index:04d}.npy"
                np.save(self.directory / entry[key], array, allow_pickle=False)
        self.entries.append(entry)
        pending = self.directory / "metadata.tmp"
        pending.write_text(json.dumps({"schema": 1, "frames": self.entries}, indent=2), encoding="utf-8")
        pending.replace(self.directory / "metadata.json")
        LOG.info("Captura %d guardada en %s", index + 1, self.directory)
        return True


def capture(source: Source, directory: Path, depth: dict, average: int = 1,
            interactive: bool = False, limit: int | None = None) -> int:
    """Guarda pares RGB-D y compromete el manifiesto tras cada captura."""
    try:
        if average < 1 or (limit is not None and limit < 1):
            raise ValueError("El promedio y el límite deben ser positivos.")
        archive = CaptureArchive(directory, depth)
        if interactive:
            LOG.info("Pulsa S o espacio para guardar y Q o Esc para salir.")
        while limit is None or len(archive.entries) < limit:
            try:
                first = source.read()
            except StopIteration:
                break
            if interactive:
                key = preview(first, depth)
                if key in (ord("q"), 27):
                    break
                if key not in (ord("s"), 32):
                    continue
            frames = [first]
            for _ in range(average - 1):
                try:
                    frames.append(source.read())
                except StopIteration:
                    break
            archive.save(frames)
    finally:
        source.close()
        if interactive:
            cv2.destroyAllWindows()
    if not archive.entries:
        raise ValueError("La sesión no contiene capturas guardadas.")
    return len(archive.entries)

