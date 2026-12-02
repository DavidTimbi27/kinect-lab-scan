"""Contratos RGB-D y carga de configuración."""
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol
from datetime import datetime, timezone

import numpy as np
import yaml
from numpy.typing import NDArray


@dataclass(frozen=True)
class Intrinsic:
    """Intrínsecos pinhole en píxeles."""
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self) -> None:
        if (min(self.width, self.height) <= 0 or min(self.fx, self.fy) <= 0 or
                not np.isfinite((self.fx, self.fy, self.cx, self.cy)).all()):
            raise ValueError("Intrínsecos inválidos: se requieren dimensiones y focales positivas y valores finitos.")

    def matrix(self) -> NDArray:
        """Devuelve la matriz de cámara."""
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]])

    def unproject(self, u: NDArray, v: NDArray, z_m: NDArray) -> NDArray:
        """Retroproyecta píxeles con profundidad axial en metros."""
        return np.stack(((u-self.cx)*z_m/self.fx, (v-self.cy)*z_m/self.fy, z_m), axis=-1)


@dataclass
class Frame:
    """Color RGB y profundidad axial en mm sobre la misma cuadrícula."""
    rgb: NDArray[np.uint8]
    mm: NDArray[np.uint16]
    intrinsic: Intrinsic | None
    timestamp: str
    sensor: str
    calibration: dict
    xyz_m: NDArray[np.float32] | None = None
    color_valid: NDArray[np.bool_] | None = None


class Source(Protocol):
    """Fuente con fin de flujo señalado por StopIteration."""
    def read(self) -> Frame:
        """Entrega la siguiente captura."""
        ...

    def close(self) -> None:
        """Libera los recursos."""
        ...


def now() -> str:
    """Devuelve una marca UTC ISO 8601."""
    return datetime.now(timezone.utc).isoformat()


def load_config(path: Path) -> dict:
    """Resuelve las rutas relativas al archivo YAML."""
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    depth = config["depth"]
    if not 0 < depth["min_mm"] < depth["max_mm"] <= 65535:
        raise ValueError("Configura 0 < min_mm < max_mm <= 65535.")
    for key in ("temporal_reject_mm", "spatial_median_mm", "edge_gradient_mm"):
        value = depth.get(key, 0)
        if type(value) is not int or not 0 <= value <= 65535:
            raise ValueError(f"depth.{key} debe ser un entero entre 0 y 65535.")
    config["paths"] = {key: path.parent / value for key, value in config["paths"].items()}
    return config


def clean_depth(mm: NDArray, depth: dict) -> NDArray[np.uint16]:
    """Convierte las muestras fuera de rango y centinelas a cero."""
    valid = (mm >= depth["min_mm"]) & (mm <= depth["max_mm"])
    return np.where(valid & ~np.isin(mm, depth["invalid_mm"]), mm, 0).astype(np.uint16)


def frame_metadata(frame: Frame) -> dict:
    """Serializa la procedencia y calibración de una captura."""
    return dict(timestamp=frame.timestamp, sensor=frame.sensor,
                intrinsic=asdict(frame.intrinsic) if frame.intrinsic is not None else None,
                calibration=frame.calibration, depth_unit="mm", alignment="depth_grid")


def calibration_status(frame: Frame) -> str:
    """Clasifica los intrínsecos según su procedencia en el manifiesto."""
    if frame.sensor == "synthetic_room" or frame.calibration.get("depth_intrinsic_verified") is True:
        return "verificados"
    return "provisionales"


def finite_pose(value: object) -> NDArray[np.float64]:
    """Valida una matriz homogénea antes de aplicarla."""
    pose = np.asarray(value, dtype=np.float64)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError("La pose debe ser una matriz 4×4 con valores finitos.")
    return pose

