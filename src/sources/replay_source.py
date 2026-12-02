"""Lectura del manifiesto de una sesión RGB-D."""
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from ..model import Frame, Intrinsic


class ReplaySource:
    """Reproduce capturas en el orden del manifiesto."""
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        with (directory / "metadata.json").open(encoding="utf-8") as stream:
            metadata = json.load(stream)
        if any(item.get("sensor") == "kinect_v1_sdk_1_8" and "xyz_m" not in item
               for item in metadata["frames"]):
            logging.getLogger(__name__).warning(
                "Sesión Kinect histórica %s: la geometría usa los intrínsecos archivados sin XYZ de fábrica.",
                directory.name,
            )
        self.entries = iter(metadata["frames"])

    def read(self) -> Frame:
        """Carga y comprueba un par de imágenes."""
        item = next(self.entries)
        camera = Intrinsic(**item["intrinsic"]) if item["intrinsic"] is not None else None
        rgb = cv2.imdecode(np.fromfile(self.directory / item["rgb"], dtype=np.uint8), cv2.IMREAD_COLOR)
        mm = np.load(self.directory / item["depth"], allow_pickle=False)
        shape = (camera.height, camera.width) if camera is not None else mm.shape
        if rgb is None or rgb.shape != (*shape, 3) or mm.shape != shape or mm.dtype != np.uint16:
            raise ValueError(f"Captura inválida en índice {item['index']}")
        if item["depth_unit"] != "mm" or item["alignment"] != "depth_grid":
            raise ValueError("La sesión debe contener profundidad en mm y RGB alineado a profundidad.")
        xyz = self._load_optional(item, "xyz_m", (*shape, 3), np.float32)
        color_valid = self._load_optional(item, "color_valid", shape, np.bool_)
        if mm.ndim != 2 or (camera is None and xyz is None):
            raise ValueError(f"Falta la geometría calibrada de la captura {item['index']}")
        return Frame(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), mm, camera, item["timestamp"],
                     item["sensor"], item["calibration"], xyz, color_valid)

    def _load_optional(self, item: dict, key: str, shape: tuple[int, ...],
                       dtype: type) -> np.ndarray | None:
        """Carga un campo de captura adicional cuando consta en el manifiesto."""
        if key not in item:
            return None
        array = np.load(self.directory / item[key], allow_pickle=False)
        if array.shape != shape or array.dtype != dtype:
            raise ValueError(f"Campo {key} inválido en captura {item['index']}")
        return array

    def close(self) -> None:
        """Cada captura se abre y cierra durante la lectura."""

