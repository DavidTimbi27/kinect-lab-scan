"""Captura del SDK v1.8 con color registrado a profundidad."""
import logging
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from ..model import Frame, Intrinsic, now

LOG = logging.getLogger(__name__)


def align_color(rgb: np.ndarray, mm: np.ndarray, xy: np.ndarray, z: np.ndarray,
                *, return_mask: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Muestrea el RGB y oculta puntos detrás de otros en el mismo píxel."""
    height, width = rgb.shape[:2]
    x, y = xy[..., 0], xy[..., 1]
    valid = (mm > 0) & (z > 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
    pixels = y[valid].astype(np.intp) * width + x[valid]
    depths = z[valid].astype(np.float32)
    nearest = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(nearest, pixels, depths)
    keep = depths <= nearest[pixels] + 40
    aligned = np.zeros((*mm.shape, 3), np.uint8)
    indices = np.flatnonzero(valid)[keep]
    aligned.reshape(-1, 3)[indices] = rgb.reshape(-1, 3)[pixels[keep]]
    if return_mask:
        mask = np.zeros(mm.shape, dtype=bool)
        mask.ravel()[indices] = True
        return aligned, mask
    return aligned


class KinectSource:
    """Lee pares de 640×480 del puente de Windows."""

    def __init__(self, settings: dict, sweep_average: int | None = None, *,
                 station_tilts: tuple[int, ...] = (), pairs: int = 5, settle_s: float = 3) -> None:
        if sys.platform != "win32":
            raise RuntimeError("El Kinect requiere Windows y SDK v1.8. En Linux usa replay.")
        calibration = settings.get("depth_intrinsic")
        verified = settings.get("depth_intrinsic_verified") is True
        if calibration is not None and not verified:
            LOG.warning("Se ignoraron depth_intrinsic sin depth_intrinsic_verified: true.")
        self.intrinsic = Intrinsic(**calibration) if calibration is not None and verified else None
        if self.intrinsic is not None and (self.intrinsic.width, self.intrinsic.height) != (640, 480):
            raise ValueError("El SDK usa 640×480.")
        self.override = settings.get("color_registration")
        if self.override is not None and self.intrinsic is None:
            raise ValueError("color_registration requiere depth_intrinsic calibrados y verificados.")
        self.sweep = sweep_average is not None
        self.stations = bool(station_tilts)
        if sweep_average is not None and sweep_average < 1:
            raise ValueError('El promedio debe ser positivo.')
        options = ['-VerticalSweep', '-FramesPerPose', str(sweep_average)] if self.sweep else []
        if self.stations:
            options = ['-StationTilts:' + ','.join(map(str, station_tilts)),
                       '-FramesPerPose', str(pairs), '-SettleMs', str(round(settle_s * 1000))]
        self.process = subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
             str(Path(__file__).with_name("kinect_bridge.ps1")), *options],
            stdin=subprocess.PIPE if self.stations else subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

    def begin_station(self) -> None:
        """Autoriza un barrido vertical en la posición horizontal actual."""
        self.process.stdin.write(b"station\n")
        self.process.stdin.flush()

    def read(self) -> Frame:
        """Aplica el mapa de fábrica o la calibración explícita."""
        n = 640 * 480
        stations = getattr(self, "stations", False)
        size = n*22 + (8 if stations else 4 if self.sweep else 0)
        packet = self.process.stdout.read(size)
        if len(packet) != size:
            if self.sweep and not packet and self.process.wait(timeout=3) == 0:
                warning = self.process.stderr.read().decode(errors="replace").strip()
                if warning:
                    logging.getLogger(__name__).warning("%s", warning)
                raise StopIteration
            error = self.process.stderr.read().decode(errors="replace").strip()
            raise RuntimeError(f"Sin RGB-D. Revisa alimentación, USB y SDK v1.8. {error}")
        mm = np.frombuffer(packet, "<u2", n).reshape(480, 640)
        rgb = np.ascontiguousarray(np.frombuffer(packet, np.uint8, n*4, n*2)
                                   .reshape(480, 640, 4)[..., 2::-1])
        xy = np.frombuffer(packet, "<i2", n*2, n*6).reshape(480, 640, 2)
        xyz = np.frombuffer(packet, "<f4", n*3, n*10).reshape(480, 640, 3)
        z = xyz[..., 2] * 1000
        calibration = {"registration": "Kinect SDK 1.8 CoordinateMapper",
                       "xyz": "MapDepthFrameToSkeletonFrame"}
        if self.override is not None:
            v, u = np.indices(mm.shape)
            model = self.intrinsic
            xyz = (np.stack(((u-model.cx)/model.fx, (v-model.cy)/model.fy,
                             np.ones_like(u)), axis=-1) * mm[..., None] / 1000).astype(np.float32)
            rotation = np.asarray(self.override["rotation_depth_to_rgb"], dtype=float)
            translation = np.asarray(self.override["translation_depth_to_rgb_m"], dtype=float)
            camera = Intrinsic(**self.override["rgb_intrinsic"])
            if (camera.width, camera.height) != (640, 480):
                raise ValueError("La calibración RGB debe corresponder a 640×480.")
            xyz_rgb = xyz @ rotation.T + translation
            distortion = np.asarray(self.override.get("rgb_distortion", []), dtype=float)
            mapped, _ = cv2.projectPoints(xyz_rgb.reshape(-1, 3), np.zeros(3), np.zeros(3),
                                          camera.matrix().astype(float), distortion)
            xy = np.rint(np.clip(mapped.reshape(*mm.shape, 2), -32768, 32767)).astype(np.int32)
            z = xyz_rgb[..., 2] * 1000
            calibration = {"registration": "pinhole_depth_to_rgb", "xyz": "pinhole_calibrated", **self.override}
        if self.sweep:
            calibration['tilt_deg'] = int.from_bytes(packet[n*22:], 'little', signed=True)
        if stations:
            requested, actual = np.frombuffer(packet, "<i4", 2, n*22)
            calibration.update(tilt_requested_deg=int(requested), tilt_actual_deg=int(actual), tilt_deg=int(actual))
        if self.intrinsic is not None:
            calibration["depth_intrinsic_verified"] = True
        aligned, color_valid = align_color(rgb, mm, xy, z, return_mask=True)
        return Frame(aligned, mm, self.intrinsic, now(), "kinect_v1_sdk_1_8", calibration,
                     xyz, color_valid)

    def close(self) -> None:
        """Termina el puente y cierra sus descriptores."""
        if getattr(self, "stations", False) and self.process.poll() is None:
            try:
                self.process.stdin.write(b"stop\n")
                self.process.stdin.flush()
                self.process.wait(timeout=5)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                pass
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(timeout=5)
        if getattr(self, "stations", False):
            self.process.stdin.close()
        self.process.stdout.close()
        self.process.stderr.close()
