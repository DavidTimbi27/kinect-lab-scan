"""Compara los filtros de fase A sobre las mismas parejas de profundidad."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .capture import average_at_pose
from .model import Frame, clean_depth, load_config
from .reconstruct import project
from .sources.kinect_source import KinectSource
from .sources.synthetic_source import SyntheticSource


def legacy_mean(frames: list[Frame], depth: dict) -> np.ndarray:
    """Reproduce el promedio previo de profundidad, sin selección de color."""
    samples = np.stack([clean_depth(frame.mm, depth) for frame in frames])
    counts = np.count_nonzero(samples, axis=0)
    mean = np.divide(samples.sum(axis=0), counts, out=np.zeros(counts.shape), where=counts > 0)
    return np.rint(mean).astype(np.uint16)


def synthetic_pairs() -> tuple[list[Frame], np.ndarray, np.ndarray]:
    """Genera un salto, una sombra y una franja con profundidades alternantes."""
    frame = SyntheticSource(1).read()
    height, width = frame.mm.shape
    truth = np.full((height, width), 1000, dtype=np.uint16)
    truth[:, width//2:] = 1600
    truth[:, width//2] = 0
    flying = np.zeros_like(truth, dtype=bool)
    flying[2::8, width//2 - 1] = True
    flying[2::8, 8] = True
    frames = []
    for index in range(5):
        mm = truth.copy()
        if index >= 3:
            mm[:, width//4:width//4 + 8] = 1600
        mm[flying] = 1300
        frames.append(replace(frame, mm=mm))
    return frames, truth, flying


def depth_counts(mm: np.ndarray, truth: np.ndarray, flying: np.ndarray) -> dict:
    """Cuenta mediciones esperadas, espurias y eliminadas en el caso conocido."""
    return {
        "intermediate_mm_pixels": int(np.count_nonzero((mm > 1000) & (mm < 1600))),
        "flying_pixels_remaining": int(np.count_nonzero(mm[flying])),
        "shadow_pixels_filled": int(np.count_nonzero(mm[truth == 0])),
        "known_surface_pixels_removed": int(np.count_nonzero((truth > 0) & ~flying & (mm == 0))),
    }


def benchmark(args: argparse.Namespace, config: dict) -> dict:
    """Mide lotes sin guardar capturas ni mover el motor."""
    depth = config["depth"]
    fixture, truth, flying = synthetic_pairs()
    source = KinectSource(config["capture"]) if args.source == "kinect" else None
    report = {"source": args.source, "batches": args.batches, "depth": depth, "samples": []}
    try:
        for _ in range(args.batches):
            start = perf_counter()
            frames = [source.read() for _ in range(config["capture"]["average"])] if source else fixture
            read_ms = (perf_counter() - start) * 1000 if source else None
            before = legacy_mean(frames, depth)
            start = perf_counter()
            filtered = average_at_pose(frames, depth)
            filter_ms = (perf_counter() - start) * 1000
            start = perf_counter()
            cloud = project(filtered, depth)
            project_ms = (perf_counter() - start) * 1000
            observed = np.stack([clean_depth(frame.mm, depth) for frame in frames])
            after = filtered.mm
            holes = ~np.any(observed, axis=0)
            sample = {
                "read_batch_ms": read_ms,
                "filter_ms": filter_ms,
                "project_ms": project_ms,
                "pairs": len(frames),
                "legacy_mean_depth_pixels": int(np.count_nonzero(before)),
                "filtered_depth_pixels": int(np.count_nonzero(after)),
                "legacy_unobserved_depth_pixels": int(np.count_nonzero(
                    (before > 0) & ~np.any(observed == before, axis=0))),
                "filtered_unobserved_depth_pixels": int(np.count_nonzero(
                    (after > 0) & ~np.any(observed == after, axis=0))),
                "input_holes_filled": int(np.count_nonzero(after[holes])),
                "points": len(cloud.points),
            }
            if filtered.xyz_m is not None:
                xyz = filtered.xyz_m
                valid = (after > 0) & np.isfinite(xyz).all(axis=-1) & (xyz[..., 2] > 0)
                sample["unmapped_color_pixels"] = int(np.count_nonzero(valid & ~filtered.color_valid))
                sample["invalid_xyz_pixels"] = int(np.count_nonzero((after > 0) & ~valid))
                axial_error = np.abs(xyz[..., 2][valid] * 1000 - after[valid])
                sample["sdk_z_error_mm_p95"] = float(np.percentile(axial_error, 95)) if axial_error.size else None
            if source is None:
                sample["synthetic_before"] = depth_counts(before, truth, flying)
                sample["synthetic_after"] = depth_counts(after, truth, flying)
            report["samples"].append(sample)
    finally:
        if source is not None:
            source.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("synthetic", "kinect"), default="synthetic")
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.yaml")
    args = parser.parse_args()
    if args.batches < 1:
        parser.error("--batches debe ser positivo.")
    try:
        report = benchmark(args, load_config(args.config))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"No se pudo medir fase A. {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
