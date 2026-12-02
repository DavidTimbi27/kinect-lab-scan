"""Restricciones ICP y optimización robusta de un grafo de poses RGB-D."""

from itertools import combinations

import numpy as np
import open3d as o3d

from .model import finite_pose

REG = o3d.pipelines.registration


def rotation_degrees(transform: np.ndarray) -> float:
    """Devuelve el ángulo de rotación de una transformación rígida."""
    return float(np.degrees(np.arccos(np.clip((np.trace(transform[:3, :3]) - 1) / 2, -1, 1))))


def refine_edge(source: o3d.geometry.PointCloud, target: o3d.geometry.PointCloud,
                prior: np.ndarray, settings: dict, loop: bool) -> tuple[dict, np.ndarray | None]:
    """Prueba solapamiento, registra por ICP punto a plano y calcula información."""
    threshold = settings["icp_m"]
    record = dict(accepted=False, fitness=None, inlier_rmse_m=None, initial_fitness=None, correspondences=0)
    if min(len(source.points), len(target.points)) < 50:
        return {**record, "reason": "puntos_insuficientes"}, None
    overlap = REG.evaluate_registration(source, target, threshold, prior)
    record["initial_fitness"] = float(overlap.fitness)
    if overlap.fitness < settings.get("edge_min_initial_overlap", 0.12):
        return {**record, "fitness": float(overlap.fitness),
                "inlier_rmse_m": float(overlap.inlier_rmse) if overlap.fitness > 0 else None,
                "reason": "solapamiento_inicial_insuficiente"}, None
    fine_distance = settings.get("edge_fine_m", threshold)
    coarse = REG.registration_icp(source, target, threshold, prior,
                                  REG.TransformationEstimationPointToPlane(),
                                  REG.ICPConvergenceCriteria(max_iteration=40))
    if not np.isfinite(coarse.transformation).all():
        return {**record, "reason": "transformacion_no_finita"}, None
    result = REG.registration_icp(source, target, fine_distance, coarse.transformation,
                                  REG.TransformationEstimationPointToPlane(),
                                  REG.ICPConvergenceCriteria(max_iteration=25))
    transform = result.transformation
    fitness, rmse = float(result.fitness), float(result.inlier_rmse)
    record.update(fitness=fitness if np.isfinite(fitness) else None,
                  inlier_rmse_m=rmse if fitness > 0 and np.isfinite(rmse) else None,
                  correspondences=len(result.correspondence_set))
    if not np.isfinite(transform).all() or not np.isfinite([fitness, rmse]).all():
        return {**record, "reason": "transformacion_no_finita"}, None
    record["source_to_target"] = transform.tolist()
    delta = transform @ np.linalg.inv(prior)
    if fitness < settings["loop_fitness" if loop else "min_fitness"] or record["correspondences"] < 30:
        return {**record, "reason": "fitness_o_correspondencias_insuficientes"}, None
    if rmse > min(settings["max_rmse_m"], settings.get("edge_max_rmse_m", settings["max_rmse_m"])):
        return {**record, "reason": "rmse_excesivo"}, None
    if (np.linalg.norm(delta[:3, 3]) > settings["loop_correction_m"] or
            rotation_degrees(delta) > settings["loop_correction_deg"]):
        return {**record, "reason": "correccion_excesiva_desde_pose_inicial"}, None
    information = REG.get_information_matrix_from_point_clouds(source, target, fine_distance, transform)
    if not np.isfinite(information).all() or information[5, 5] < 30:
        return {**record, "reason": "informacion_insuficiente"}, None
    return {**record, "accepted": True, "reason": "umbral_icp_superado",
            "information": information.tolist()}, information


def add_edges(graph: REG.PoseGraph, clouds: list[o3d.geometry.PointCloud], settings: dict,
              records: list[dict], *, odometry: set[tuple[int, int]] = frozenset(),
              reserved: set[tuple[int, int]] = frozenset()) -> None:
    """Evalúa todos los pares pendientes; los cierres entran como inciertos."""
    known = {(record["source"], record["target"]) for record in records}
    poses = [finite_pose(node.pose) for node in graph.nodes]
    inverse = [np.linalg.inv(pose) for pose in poses]
    for i, j in combinations(range(len(clouds)), 2):
        pair = (i, j)
        if pair in known:
            continue
        loop = pair not in odometry
        edge = dict(source=i, target=j, loop=loop, uncertain=loop)
        if pair in reserved:
            records.append({**edge, "accepted": False, "fitness": None, "inlier_rmse_m": None,
                            "reason": "reservada_para_validacion"})
            continue
        record, information = refine_edge(clouds[i], clouds[j], inverse[j] @ poses[i], settings, loop)
        records.append({**edge, **record})
        if information is not None:
            graph.edges.append(REG.PoseGraphEdge(i, j, np.asarray(record["source_to_target"]),
                                                  information, uncertain=loop))


def components(size: int, edges: list) -> list[list[int]]:
    """Devuelve las componentes conectadas por las restricciones disponibles."""
    adjacent = [set() for _ in range(size)]
    for edge in edges:
        i, j = edge.source_node_id, edge.target_node_id
        adjacent[i].add(j)
        adjacent[j].add(i)
    groups = []
    remaining = set(range(size))
    while remaining:
        root = min(remaining)
        remaining.remove(root)
        group, pending = [root], [root]
        while pending:
            for node in sorted(adjacent[pending.pop()] & remaining):
                remaining.remove(node)
                pending.append(node)
                group.append(node)
        groups.append(sorted(group))
    return groups


def optimize(graph: REG.PoseGraph, records: list[dict], settings: dict) -> REG.PoseGraph:
    """Aplica line process por componente y conserva anclas y diagnósticos."""
    original = [finite_pose(node.pose).copy() for node in graph.nodes]
    edges = list(graph.edges)
    result = REG.PoseGraph()
    for pose in original:
        result.nodes.append(REG.PoseGraphNode(pose))
    for group in components(len(original), edges):
        if len(group) < 2:
            continue
        positions = {node: index for index, node in enumerate(group)}
        local = REG.PoseGraph()
        for index in group:
            local.nodes.append(REG.PoseGraphNode(original[index]))
        for edge in edges:
            if edge.source_node_id in positions:
                local.edges.append(REG.PoseGraphEdge(positions[edge.source_node_id],
                                   positions[edge.target_node_id], edge.transformation,
                                   edge.information, edge.uncertain, edge.confidence))
        REG.global_optimization(local, REG.GlobalOptimizationLevenbergMarquardt(),
                                REG.GlobalOptimizationConvergenceCriteria(),
                                REG.GlobalOptimizationOption(
                                    max_correspondence_distance=settings.get("edge_fine_m", settings["icp_m"]),
                                    edge_prune_threshold=settings.get("edge_prune_threshold", 0.25),
                                    preference_loop_closure=settings.get("edge_loop_preference", 0.5),
                                    reference_node=0))
        for subgroup in components(len(group), list(local.edges)):
            anchor = subgroup[0]
            alignment = original[group[anchor]] @ np.linalg.inv(finite_pose(local.nodes[anchor].pose))
            for index in subgroup:
                result.nodes[group[index]].pose = finite_pose(alignment @ local.nodes[index].pose)
        for edge in local.edges:
            result.edges.append(REG.PoseGraphEdge(group[edge.source_node_id], group[edge.target_node_id],
                                edge.transformation, edge.information, edge.uncertain, edge.confidence))
    surviving = {(edge.source_node_id, edge.target_node_id): edge.confidence for edge in result.edges}
    for record in records:
        if record["accepted"]:
            pair = (record["source"], record["target"])
            record["accepted_before_optimization"] = True
            if pair in surviving:
                record["line_process_confidence"] = float(surviving[pair])
            else:
                record.update(accepted=False, reason="podada_line_process")
    return result
