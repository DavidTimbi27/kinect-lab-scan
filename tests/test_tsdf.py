"""Pruebas de la convención de poses, integración RGB8 y visor TSDF."""

from dataclasses import asdict, replace
import json

import numpy as np
import open3d as o3d
import pytest

from src import web_viewer
from src.benchmark_tsdf import plane_thickness
from src.capture import capture
from src.model import Frame, Intrinsic
from src.reconstruct import reconstruct
from src.sources.replay_source import ReplaySource
from src.sources.synthetic_source import SyntheticSource
from src.tsdf import TSDFSettings, fuse_frames, integrate_frame

SETTINGS = TSDFSettings(0.01, 0.04, 3.25, 1000)
DEPTH = dict(min_mm=500, max_mm=4000, invalid_mm=[0])


def flat_frame() -> Frame:
    """Crea una pared roja a dos metros para medir el marco de salida."""
    camera = Intrinsic(64, 48, 80, 90, 31.5, 23.5)
    rgb = np.zeros((48, 64, 3), dtype=np.uint8)
    rgb[..., 0] = 255
    return Frame(rgb, np.full((48, 64), 2000, np.uint16), camera, "", "test_sensor", {})


def test_integration_calls_native_with_inverse_of_camera_to_world():
    frame = flat_frame()
    frame.mm[0, 0] = 3300
    pose = np.eye(4)
    pose[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    pose[:3, 3] = [0.25, -0.5, 0.75]

    class Spy:
        def integrate(self, rgbd, camera, extrinsic):
            np.testing.assert_allclose(extrinsic, np.linalg.inv(pose))
            assert camera.get_focal_length() == (80, 90)
            np.testing.assert_array_equal(np.asarray(rgbd.color)[0, 1], [255, 0, 0])
            assert np.asarray(rgbd.depth)[0, 0] == 0
            assert np.asarray(rgbd.depth)[0, 1] == 2

    assert integrate_frame(Spy(), frame, pose, DEPTH, SETTINGS) >= 0
    with pytest.raises(ValueError, match="invertible"):
        integrate_frame(Spy(), frame, np.zeros((4, 4)), DEPTH, SETTINGS)


def test_open3d_places_plane_at_world_height_and_extracts_rgb8_mesh():
    pose = np.eye(4)
    pose[2, 3] = 0.5
    fused = fuse_frames([flat_frame()], [pose], DEPTH, SETTINGS)
    assert np.median(np.asarray(fused.cloud.points)[:, 2]) == pytest.approx(2.5, abs=0.005)
    assert np.asarray(fused.cloud.colors)[:, 0].mean() > 0.95
    assert np.asarray(fused.cloud.colors)[:, 1].max() == 0
    assert fused.metrics["triangles"] == len(fused.mesh.triangles)
    assert fused.metrics["intrinsics_status"] == "provisionales"
    assert len(fused.metrics["integrate_ms_by_frame"]) == 1
    assert fused.metrics["process_rss_sampled_increase_mib"] >= 0


def test_tsdf_validates_pose_count_intrinsics_and_units():
    with pytest.raises(ValueError, match="Integración TSDF"):
        fuse_frames([], [np.eye(4)], DEPTH, SETTINGS)
    with pytest.raises(ValueError, match="intrínsecos en el manifiesto"):
        fuse_frames([replace(flat_frame(), intrinsic=None)], [np.eye(4)], DEPTH, SETTINGS)
    with pytest.raises(ValueError, match="1000"):
        replace(SETTINGS, depth_scale=1)


def test_capture_archives_provisional_sdk_pinhole_for_tsdf(tmp_path):
    original = flat_frame()
    v, u = np.indices(original.mm.shape)
    xyz = original.intrinsic.unproject(u, v, original.mm / 1000).astype(np.float32)
    frame = replace(original, intrinsic=None, xyz_m=xyz, sensor="kinect_v1_sdk_1_8",
                    calibration={"xyz": "MapDepthFrameToSkeletonFrame"})

    class Source:
        def read(self):
            return frame

        def close(self):
            pass

    directory = tmp_path / "sdk"
    capture(Source(), directory, DEPTH, limit=1)
    archived = ReplaySource(directory).read()
    assert archived.intrinsic.fx == pytest.approx(80)
    assert archived.intrinsic.fy == pytest.approx(90)
    assert archived.calibration["depth_intrinsic_verified"] is False


def test_web_uses_tsdf_cloud_without_loading_captures(tmp_path, monkeypatch):
    fused = fuse_frames([flat_frame()], [np.eye(4)], DEPTH, SETTINGS)
    metrics = fused.write(tmp_path)
    report = {"reconstruction": {"captures": 1, "tsdf": metrics}}
    (tmp_path / "reporte.json").write_text(json.dumps(report), encoding="utf-8")
    expected = o3d.io.read_point_cloud(str(tmp_path / metrics["cloud_file"]))

    def fail(*args):
        pytest.fail("El visor TSDF intentó reproyectar las capturas.")

    def compare(cloud):
        np.testing.assert_array_equal(cloud.points, expected.points)
        np.testing.assert_array_equal(cloud.colors, expected.colors)
        return "{}"

    monkeypatch.setattr(web_viewer, "build_cloud", fail)
    monkeypatch.setattr(web_viewer, "specification", compare)
    monkeypatch.setattr(web_viewer, "get_plotlyjs", lambda: "")
    assert web_viewer.export_web(tmp_path / "sin_capturas", tmp_path).is_file()


def test_web_caps_dense_tsdf_without_modifying_export(tmp_path, monkeypatch):
    fused = fuse_frames([flat_frame()], [np.eye(4)], DEPTH, SETTINGS)
    metrics = fused.write(tmp_path)
    (tmp_path / "reporte.json").write_text(json.dumps({"reconstruction": {"captures": 1, "tsdf": metrics}}))
    cloud_file = tmp_path / metrics["cloud_file"]
    original = cloud_file.read_bytes()
    monkeypatch.setattr(web_viewer, "WEB_POINT_LIMIT", 9)

    def check_sample(cloud):
        assert len(cloud.points) == len(cloud.colors) == 9
        return "{}"

    monkeypatch.setattr(web_viewer, "specification", check_sample)
    monkeypatch.setattr(web_viewer, "get_plotlyjs", lambda: "")
    html = web_viewer.export_web(tmp_path / "sin_capturas", tmp_path).read_text(encoding="utf-8")
    assert f"9 de {metrics['points']:,}".replace(",", " ") + " puntos" in html
    assert cloud_file.read_bytes() == original


def test_reconstruction_exports_the_canonical_tsdf_surface(tmp_path):
    session, output = tmp_path / "raw", tmp_path / "output"
    capture(SyntheticSource(1), session, DEPTH)
    config = {"depth": DEPTH, "registration": {"voxel_m": 0.045, "loop_gap": 5},
              "tsdf": asdict(replace(SETTINGS, voxel_length=0.025, sdf_trunc=0.08))}
    report = reconstruct(session, output, config, "rgbd")
    cloud = o3d.io.read_point_cloud(str(output / report["tsdf"]["cloud_file"]))
    mesh = o3d.io.read_triangle_mesh(str(output / report["tsdf"]["mesh_file"]))
    assert report["intrinsics_status"] == "verificados"
    assert report["points"] == len(cloud.points) > 0
    assert report["tsdf"]["triangles"] == len(mesh.triangles) > 0


def test_plane_thickness_measures_two_layers_on_same_footprint():
    v, u = np.indices((25, 25))
    plane = np.column_stack((u.ravel() / 20, v.ravel() / 20, np.zeros(u.size)))
    before = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack([plane, plane + [0, 0, 0.05]])))
    after = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(plane))
    report = plane_thickness(before, after)
    assert report["before"]["samples"] >= 1.8 * report["tsdf"]["samples"]
    assert report["before"]["std_mm"] == pytest.approx(25, abs=0.2)
    assert report["tsdf"]["std_mm"] == pytest.approx(0)
