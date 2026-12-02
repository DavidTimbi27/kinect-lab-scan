"""Proyección métrica, registro por pares y optimización del grafo."""
from copy import deepcopy
from dataclasses import dataclass
import logging
from pathlib import Path

import numpy as np
import open3d as o3d

from .model import Frame, calibration_status, clean_depth, finite_pose
from .pose_graph import add_edges, optimize, refine_edge, rotation_degrees as angle_deg
from .sources.replay_source import ReplaySource

LOG = logging.getLogger(__name__)
REG = o3d.pipelines.registration
ODO = o3d.pipelines.odometry


@dataclass
class View:
    """Representaciones de una captura para las dos rutas de registro."""
    camera: o3d.camera.PinholeCameraIntrinsic | None
    rgbd: o3d.geometry.RGBDImage | None
    cloud: o3d.geometry.PointCloud
    feature: REG.Feature | None


def rgbd_images(frame: Frame, depth: dict, grayscale: bool = False) -> o3d.geometry.RGBDImage:
    """Crea imágenes Open3D con un milímetro por unidad de entrada."""
    mm = clean_depth(frame.mm, depth)
    if frame.xyz_m is not None:
        mm[~sdk_valid(frame)] = 0
    return o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(np.ascontiguousarray(frame.rgb)),
        o3d.geometry.Image(mm),
        depth_scale=1000, depth_trunc=(depth["max_mm"]+1)/1000,
        convert_rgb_to_intensity=grayscale,
    )


def intrinsic(frame: Frame) -> o3d.camera.PinholeCameraIntrinsic:
    """Adapta intrínsecos pinhole al tipo de Open3D."""
    model = frame.intrinsic
    if model is None:
        raise ValueError("La captura no contiene intrínsecos pinhole.")
    return o3d.camera.PinholeCameraIntrinsic(model.width, model.height, model.fx, model.fy,
                                           model.cx, model.cy)


def project(frame: Frame, depth: dict) -> o3d.geometry.PointCloud:
    """Proyecta muestras válidas con ejes X derecha, Y abajo y Z delante."""
    if frame.xyz_m is None:
        cloud = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd_images(frame, depth), intrinsic(frame))
        return cloud.remove_non_finite_points()
    valid = (clean_depth(frame.mm, depth) > 0) & sdk_valid(frame)
    cloud = o3d.geometry.PointCloud()
    v, u = np.nonzero(valid)
    cloud.points = o3d.utility.Vector3dVector(points_at(frame, v, u).astype(np.float64))
    cloud.colors = o3d.utility.Vector3dVector(frame.rgb[valid].astype(np.float64) / 255)
    return cloud.remove_non_finite_points()


def sdk_valid(frame: Frame) -> np.ndarray:
    """Identifica píxeles con XYZ y color utilizables en una captura del SDK."""
    valid = finite_xyz(frame.xyz_m) & (frame.xyz_m[..., 2] > 0)
    if frame.color_valid is not None:
        valid &= frame.color_valid
    return valid


def points_at(frame: Frame, v: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Usa el pinhole de la captura o los XYZ del SDK cuando este no existe."""
    if frame.intrinsic is not None:
        return frame.intrinsic.unproject(u, v, frame.mm[v, u] / 1000)
    if frame.xyz_m is None:
        raise ValueError("Faltan los XYZ del SDK y los intrínsecos.")
    return frame.xyz_m[v, u]


def finite_xyz(xyz: np.ndarray) -> np.ndarray:
    """Identifica las posiciones con tres componentes finitas."""
    return np.isfinite(xyz).all(axis=-1)


def prepare(frame: Frame, depth: dict, voxel: float, features: bool) -> View:
    """Limpia, submuestrea y calcula normales y descriptores."""
    cloud = project(frame, depth).voxel_down_sample(voxel)
    if len(cloud.points) < 50:
        raise ValueError("Nube vacía o dispersa. Revisa profundidad, calibración y tamaño de vóxel.")
    cloud, _ = cloud.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.5)
    cloud, _ = cloud.remove_radius_outlier(nb_points=5, radius=3*voxel)
    if len(cloud.points) < 50:
        raise ValueError("Quedaron menos de 50 puntos tras el filtrado. Revisa el rango y el vóxel.")
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3*voxel, max_nn=40))
    cloud.orient_normals_towards_camera_location()
    feature = REG.compute_fpfh_feature(
        cloud, o3d.geometry.KDTreeSearchParamHybrid(radius=6*voxel, max_nn=100)
    ) if features else None
    camera = intrinsic(frame) if not features and frame.intrinsic is not None else None
    return View(camera, rgbd_images(frame, depth, True) if camera is not None else None, cloud, feature)


def register_pair(source: View, target: View, config: dict, method: str,
                  prior: np.ndarray, loop: bool = False) -> REG.RegistrationResult:
    """Estima T de origen a destino y refina con ICP punto a plano."""
    voxel, threshold = config["voxel_m"], config["icp_m"]
    prior = finite_pose(prior)
    seeds = [prior]
    if method == "fpfh":
        coarse = REG.registration_ransac_based_on_feature_matching(
            source.cloud, target.cloud, source.feature, target.feature, True, 1.8*voxel,
            REG.TransformationEstimationPointToPoint(False), 3,
            [REG.CorrespondenceCheckerBasedOnEdgeLength(0.9),
             REG.CorrespondenceCheckerBasedOnDistance(1.8*voxel)],
            REG.RANSACConvergenceCriteria(50000, 0.999),
        )
        if coarse.fitness > 0:
            seeds.append(coarse.transformation)
    elif source.camera is not None and target.camera is not None:
        if not np.allclose(source.camera.intrinsic_matrix, target.camera.intrinsic_matrix):
            raise ValueError("La odometría RGB-D requiere intrínsecos comunes.")
        success, transform, _ = ODO.compute_rgbd_odometry(
            source.rgbd, target.rgbd, source.camera, prior,
            ODO.RGBDOdometryJacobianFromHybridTerm(),
            ODO.OdometryOption(depth_diff_max=threshold),
        )
        if success:
            seeds.append(transform)
        else:
            LOG.warning("Odometría RGB-D sin solución. Se intentará ICP con la pose inicial.")
    results = []
    for seed in seeds:
        if not np.isfinite(seed).all():
            continue
        local = REG.registration_icp(source.cloud, target.cloud, threshold, seed,
                                     REG.TransformationEstimationPointToPlane(),
                                     REG.ICPConvergenceCriteria(max_iteration=55))
        if not np.isfinite(local.transformation).all():
            continue
        results.append(local)
        for initial in (seed, local.transformation):
            baseline = REG.evaluate_registration(source.cloud, target.cloud, threshold, initial)
            if baseline.fitness < 0.10:
                continue
            results.append(baseline)
            try:
                colored = REG.registration_colored_icp(
                    source.cloud, target.cloud, threshold, initial,
                    REG.TransformationEstimationForColoredICP(0.80),
                    REG.ICPConvergenceCriteria(max_iteration=30),
                )
            except RuntimeError:
                LOG.debug("ICP con color sin correspondencias suficientes.")
            else:
                if np.isfinite(colored.transformation).all():
                    results.append(colored)
    step_m = config["loop_correction_m"] if loop else config["max_step_m"]
    step_deg = config["loop_correction_deg"] if loop else config["max_step_deg"]
    inverse_prior = np.linalg.inv(prior) if loop else np.eye(4)

    def score(result: REG.RegistrationResult) -> tuple[bool, float]:
        """Prioriza soluciones compatibles con el desplazamiento esperado."""
        delta = result.transformation @ inverse_prior
        within = (np.linalg.norm(delta[:3, 3]) <= step_m and angle_deg(delta) <= step_deg)
        pairs = np.asarray(result.correspondence_set)
        if not len(pairs):
            return False, 0.0
        a = np.asarray(source.cloud.colors)[pairs[:, 0]]
        b = np.asarray(target.cloud.colors)[pairs[:, 1]]
        photometric = float(np.median(np.linalg.norm(a-b, axis=1)))
        cost = result.inlier_rmse/threshold + config["color_weight"]*photometric
        return bool(within), result.fitness * np.exp(-cost)

    if not results:
        raise ValueError("El registro no produjo candidatos con poses finitas.")
    return max(results, key=score)


def write_cloud(cloud: o3d.geometry.PointCloud, directory: Path, stem: str) -> None:
    """Escribe la nube coloreada en PLY y PCD."""
    directory.mkdir(parents=True, exist_ok=True)
    for extension in ("ply", "pcd"):
        path = directory / f"{stem}.{extension}"
        if not o3d.io.write_point_cloud(str(path), cloud):
            raise OSError(f"No se pudo escribir {path}")


def reconstruct(session: Path, output: Path, config: dict, method: str) -> dict:
    """Construye el grafo, prueba cierres de lazo y fusiona las vistas."""
    settings = config["registration"]
    source = ReplaySource(session)
    views = []
    statuses = []
    while True:
        try:
            frame = source.read()
        except StopIteration:
            break
        try:
            views.append(prepare(frame, config["depth"], settings["voxel_m"], method == "fpfh"))
            statuses.append(calibration_status(frame))
        except ValueError as error:
            raise ValueError(f"Captura {len(views)}: {error}") from error
    if not views:
        raise ValueError("La sesión no contiene capturas.")
    if method == "rgbd" and any(view.camera is None for view in views):
        LOG.info("Las vistas sin intrínsecos pinhole usan ICP inicializado con la pose previa.")
    graph = REG.PoseGraph()
    graph.nodes.append(REG.PoseGraphNode(np.eye(4)))
    pairs = []
    status = "verificados" if all(value == "verificados" for value in statuses) else "provisionales"

    def add_pair(i: int, j: int, prior: np.ndarray) -> np.ndarray | None:
        """Inicializa la odometría y la refina con ICP punto a plano."""
        a, b = views[i], views[j]
        result = register_pair(a, b, settings, method, prior)
        transform = result.transformation
        reason = "odometria_inicial_supera_umbrales"
        if not np.isfinite(transform).all() or not np.isfinite([result.fitness, result.inlier_rmse]).all():
            reason = "transformacion_no_finita"
        elif result.fitness < settings["min_fitness"]:
            reason = "fitness_insuficiente"
        elif result.inlier_rmse > settings["max_rmse_m"]:
            reason = "rmse_excesivo"
        elif np.linalg.norm(transform[:3, 3]) > settings["max_step_m"] or angle_deg(transform) > settings["max_step_deg"]:
            reason = "desplazamiento_excesivo"
        accepted = reason == "odometria_inicial_supera_umbrales"
        record = dict(source=i, target=j, loop=False, uncertain=False, accepted=accepted, reason=reason,
                      intrinsics_status=status,
                      fitness=result.fitness if np.isfinite(result.fitness) else None,
                      inlier_rmse_m=result.inlier_rmse if np.isfinite(result.inlier_rmse) else None,
                      source_to_target=transform.tolist() if np.isfinite(transform).all() else None)
        pairs.append(record)
        LOG.info("%d → %d | fitness %.3f | RMSE %.4f m | %s", i, j, result.fitness,
                 result.inlier_rmse, "aceptado" if accepted else "descartado")
        if not accepted:
            return None
        refined, information = refine_edge(a.cloud, b.cloud, transform, settings, loop=False)
        if information is not None:
            candidate = np.asarray(refined["source_to_target"])
            if np.linalg.norm(candidate[:3, 3]) <= settings["max_step_m"] and angle_deg(candidate) <= settings["max_step_deg"]:
                transform = candidate
                record.update(refined)
        if record["reason"] == "odometria_inicial_supera_umbrales":
            information = REG.get_information_matrix_from_point_clouds(a.cloud, b.cloud, settings["icp_m"], transform)
            record.update(information=information.tolist(), point_to_plane_refinement=refined["reason"])
        graph.edges.append(REG.PoseGraphEdge(i, j, transform, information, uncertain=False))
        return transform

    for j in range(1, len(views)):
        prior = np.eye(4)
        if j > 1:
            prior = np.linalg.inv(graph.nodes[j-1].pose) @ graph.nodes[j-2].pose
        transform = add_pair(j-1, j, prior)
        if transform is None:
            write_metrics(output, pairs)
            raise ValueError(f"No se pudo unir capturas {j-1} y {j}. Revisa registro_pares.json "
                             "y repite esa transición con más solapamiento o pasos más cortos.")
        graph.nodes.append(REG.PoseGraphNode(graph.nodes[j-1].pose @ np.linalg.inv(transform)))
    add_edges(graph, [view.cloud for view in views], settings, pairs)
    graph = optimize(graph, pairs, settings)
    for record in pairs:
        record["intrinsics_status"] = status
    poses = [finite_pose(node.pose).tolist() for node in graph.nodes]
    write_metrics(output, pairs)
    tsdf = None
    if config.get("tsdf") is not None:
        from .tsdf import TSDFSettings, fuse_frames, replay_frames

        surface = fuse_frames(replay_frames(session), poses, config["depth"], TSDFSettings(**config["tsdf"]))
        tsdf = surface.write(output)
        merged = surface.cloud
    else:
        merged = o3d.geometry.PointCloud()
        for view, pose in zip(views, poses):
            merged += deepcopy(view.cloud).transform(finite_pose(pose))
        merged.remove_non_finite_points()
        merged = merged.voxel_down_sample(settings["voxel_m"])
        merged.normalize_normals()
        write_cloud(merged, output, "nube_global")
    pending = output / "pose_graph.pending.json"
    o3d.io.write_pose_graph(str(pending), graph)
    if not pending.is_file() or not pending.stat().st_size:
        raise OSError("No se pudo exportar el grafo de poses.")
    pending.replace(output / "pose_graph.json")
    result = dict(captures=len(views), method=method, points=len(merged.points), pairs=pairs,
                  camera_to_global=poses, intrinsics_status=status)
    if tsdf is not None:
        result["tsdf"] = tsdf
        result["intrinsics_status"] = tsdf["intrinsics_status"]
    return result


def write_metrics(output: Path, pairs: list[dict]) -> None:
    """Conserva el diagnóstico también si falla una arista consecutiva."""
    import json
    output.mkdir(parents=True, exist_ok=True)
    (output / "registro_pares.json").write_text(json.dumps(pairs, indent=2, allow_nan=False), encoding="utf-8")

