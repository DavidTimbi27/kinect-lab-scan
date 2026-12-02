"""Regresiones del grafo multiway y sus comparaciones reservadas."""

import numpy as np
import open3d as o3d
import pytest

from src.benchmark_pose_graph import compare_pair, plane_std
from src.__main__ import write_report
from src.pose_graph import REG, add_edges, components, optimize

SETTINGS = dict(icp_m=0.09, edge_fine_m=0.055, edge_min_initial_overlap=0.12,
                min_fitness=0.38, loop_fitness=0.55, max_rmse_m=0.065,
                loop_correction_m=0.35, loop_correction_deg=20, edge_prune_threshold=0.25)


def xyz_cloud():
    generator = np.random.default_rng(13)
    a, b = generator.uniform(-0.5, 0.5, (2, 300))
    xyz = np.concatenate([np.column_stack((a, b, np.zeros_like(a)))[:, order]
                          for order in ([0, 1, 2], [2, 0, 1], [1, 2, 0])])
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    cloud.estimate_normals()
    return cloud


def test_all_pairs_are_audited_and_only_eligible_loops_enter_graph():
    base = xyz_cloud()
    far = xyz_cloud().translate((10, 0, 0))
    graph = REG.PoseGraph()
    for _ in range(4):
        graph.nodes.append(REG.PoseGraphNode(np.eye(4)))
    records = []
    add_edges(graph, [base, base, base, far], SETTINGS, records,
              odometry={(0, 1)}, reserved={(1, 2)})
    indexed = {(r["source"], r["target"]): r for r in records}
    assert len(indexed) == 6
    assert indexed[0, 2]["accepted"] and indexed[0, 2]["uncertain"]
    assert np.asarray(indexed[0, 2]["information"]).shape == (6, 6)
    assert indexed[1, 2]["reason"] == "reservada_para_validacion"
    assert indexed[0, 3]["reason"] == "solapamiento_inicial_insuficiente"
    assert len(graph.edges) == 2


def test_open3d_line_process_prunes_inconsistent_loop_and_keeps_anchor():
    graph = REG.PoseGraph()
    anchor = np.eye(4)
    anchor[2, 3] = 0.5
    for _ in range(3):
        graph.nodes.append(REG.PoseGraphNode(anchor))
    transform = np.eye(4)
    transform[0, 3] = 2
    for i, j, pose, uncertain in [(0, 1, np.eye(4), False), (1, 2, np.eye(4), False), (0, 2, transform, True)]:
        graph.edges.append(REG.PoseGraphEdge(i, j, pose, np.eye(6) * 500, uncertain))
    records = [{"source": i, "target": j, "accepted": True} for i, j in [(0, 1), (1, 2), (0, 2)]]
    result = optimize(graph, records, SETTINGS)
    assert len(result.edges) == 2
    assert records[2]["reason"] == "podada_line_process"
    assert records[2]["accepted_before_optimization"] is True
    assert records[2]["accepted"] is False
    np.testing.assert_allclose(result.nodes[0].pose, anchor)
    assert components(4, list(result.edges)) == [[0, 1, 2], [3]]


def test_validation_compares_same_cells_and_detects_planar_spread():
    cells = {(i, 0): 0 for i in range(11)}
    before = [cells, {k: 0.035 for k in cells}]
    after = [cells, {(i, 0): 0.007 for i in range(10)}]
    result = compare_pair((0, 1), before, after)
    assert result["matched_cells"] == 10
    assert result["before_cells_total"] == 11
    assert result["before"] == {"median_mm": 35, "p95_mm": 35}
    assert result["after"] == {"median_mm": 7, "p95_mm": 7}
    a, b = np.meshgrid(np.arange(5), np.arange(5))
    plane = np.column_stack((a.ravel(), b.ravel(), np.zeros(a.size)))
    assert plane_std([plane]) == {"samples": 25, "std_mm": 0}
    assert plane_std([plane, plane + [0, 0, 0.04]])["std_mm"] == pytest.approx(20 * np.sqrt(50/49))


def test_report_keeps_reason_when_a_rejected_edge_has_no_rmse(tmp_path):
    path = tmp_path / "reporte.json"
    row = dict(source=0, target=2, loop=True, accepted=False, fitness=0,
               inlier_rmse_m=None, reason="solapamiento_inicial_insuficiente")
    write_report(path, dict(session="demo", reconstruction={"pairs": [row]}, time_s={}, parameters={}))
    assert "0.000 | — | solapamiento_inicial_insuficiente" in path.with_suffix(".md").read_text(encoding="utf-8")
