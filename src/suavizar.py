"""Suaviza una malla TSDF y exporta sus vértices como nube de puntos."""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from .__main__ import session_name
from .model import load_config


def smooth(source: Path, output: Path, iterations: int) -> dict:
    """Aplica Taubin a los vértices, preservando conectividad y color."""
    if not 1 <= iterations <= 100:
        raise ValueError("Usa entre 1 y 100 iteraciones.")
    mesh = o3d.io.read_triangle_mesh(str(source))
    if not mesh.has_triangles():
        raise ValueError(f"No pude leer una malla con triángulos en {source}.")

    filtered = mesh.filter_smooth_taubin(
        number_of_iterations=iterations, lambda_filter=0.5, mu=-0.53,
        filter_scope=o3d.geometry.FilterScope.Vertex,
    )
    xyz = np.asarray(filtered.vertices)
    if not np.isfinite(xyz).all():
        raise ValueError("El suavizado produjo vértices no finitos.")
    displacement = np.linalg.norm(xyz - np.asarray(mesh.vertices), axis=1) * 1000
    del mesh
    filtered.compute_vertex_normals()

    output.mkdir(parents=True, exist_ok=True)
    mesh_path = output / "malla_suave.ply"
    cloud_path = output / "nube_suave.ply"
    if not o3d.io.write_triangle_mesh(str(mesh_path), filtered):
        raise OSError(f"No se pudo guardar {mesh_path}.")
    triangles = len(filtered.triangles)
    cloud = o3d.geometry.PointCloud(filtered.vertices)
    if filtered.has_vertex_colors():
        cloud.colors = filtered.vertex_colors
    del filtered
    if not o3d.io.write_point_cloud(str(cloud_path), cloud):
        raise OSError(f"No se pudo guardar {cloud_path}.")
    report = {
        "iterations": iterations,
        "points": len(cloud.points),
        "triangles": triangles,
        "displacement_mm_median": float(np.median(displacement)),
        "displacement_mm_p95": float(np.percentile(displacement, 95)),
        "mesh": mesh_path.name,
        "cloud": cloud_path.name,
    }
    (output / "suavizado.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sesion")
    cli.add_argument("--config", type=Path, default=Path("config.yaml"))
    cli.add_argument("--iteraciones", type=int, default=8)
    cli.add_argument("--ver", choices=("malla", "nube"))
    args = cli.parse_args()
    try:
        config = load_config(args.config)
        directory = config["paths"]["output"] / session_name(args.sesion)
        report = smooth(directory / "malla_tsdf.ply", directory, args.iteraciones)
        print(json.dumps(report, indent=2), flush=True)
        if args.ver == "malla":
            o3d.visualization.draw_geometries([o3d.io.read_triangle_mesh(str(directory / report["mesh"]))])
        elif args.ver == "nube":
            o3d.visualization.draw_geometries([o3d.io.read_point_cloud(str(directory / report["cloud"]))])
    except (KeyError, OSError, ValueError, RuntimeError) as error:
        cli.exit(1, f"No se pudo suavizar la sesión. {error}\n")


if __name__ == "__main__":
    main()
