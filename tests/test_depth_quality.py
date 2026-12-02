"""Regresiones de filtrado y persistencia RGB-D para Kinect v1."""

from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import open3d as o3d
import pytest

from src.capture import average_at_pose, capture
from src.depth_filters import spatial_depth
from src.merge_sweeps import copy_session
from src.model import Frame, finite_pose
from src.reconstruct import prepare, project, register_pair
from src.sources import kinect_source
from src.sources.kinect_source import KinectSource
from src.sources.replay_source import ReplaySource
from src.web_viewer import build_cloud, specification

DEPTH = dict(min_mm=500, max_mm=4000, invalid_mm=[0], temporal_reject_mm=60)


def frame_at(depth: int, color: int = 0) -> Frame:
    """Simula una pareja calibrada sin instanciar el puente del sensor."""
    mm = np.full((16, 16), depth, np.uint16)
    y, x = np.indices(mm.shape, dtype=np.float32)
    xyz = np.stack((x / 25, y / 25, mm.astype(np.float32) / 1000), axis=-1)
    return Frame(np.full_like(xyz, color, dtype=np.uint8), mm, None, "", "kinect_v1_sdk_1_8",
                 {}, xyz, np.ones(mm.shape, dtype=bool))


def test_temporal_median_keeps_rgb_and_xyz_from_same_sample() -> None:
    frames = [frame_at(z, i) for i, z in enumerate([1000, 1010, 1005, 1600, 1600])]
    result = average_at_pose(frames, DEPTH)
    np.testing.assert_array_equal(result.mm, frames[1].mm)
    np.testing.assert_array_equal(result.xyz_m, frames[1].xyz_m)
    np.testing.assert_array_equal(result.rgb, frames[1].rgb)
    assert not average_at_pose([frames[0], frames[-1]], DEPTH).mm.any()
    assert np.all(average_at_pose([frames[0], frames[-1]], {**DEPTH, "temporal_reject_mm": 650}).mm == 1000)


@pytest.mark.parametrize(("median", "gradient"), [(40, 0), (0, 100), (40, 100)])
def test_filter_rejects_flying_pixels_and_keeps_step_and_shadow(median: int, gradient: int) -> None:
    mm = np.full((12, 12), 1000, dtype=np.uint16)
    mm[:, 6:] = 1600
    mm[:, 6] = 0
    mm[5, 5] = 1300
    mm[3, 3] = 1250
    expected = mm.copy()
    expected[5, 5] = expected[3, 3] = 0
    np.testing.assert_array_equal(spatial_depth(mm, median, gradient), expected)


def test_kinect_packet_retains_valid_black_and_masks_unmapped_color() -> None:
    n = 640 * 480
    mm = np.full(n, 1000, dtype="<u2")
    bgra = np.zeros((n, 4), dtype=np.uint8)
    xy = np.full((n, 2), -1, dtype="<i2")
    xy[0] = 0
    xyz = np.tile(np.array([0.12, 0.34, 1.0], dtype="<f4"), (n, 1))
    payload = b"".join(array.tobytes() for array in (mm, bgra, xy, xyz)) + (-15).to_bytes(4, "little", signed=True)
    source = KinectSource.__new__(KinectSource)
    source.process = SimpleNamespace(stdout=BytesIO(payload))
    source.sweep = True
    source.intrinsic = source.override = None
    frame = source.read()
    assert frame.intrinsic is None
    assert frame.calibration["tilt_deg"] == -15
    assert frame.color_valid.sum() == 1
    cloud = project(frame, DEPTH)
    np.testing.assert_allclose(cloud.points, xyz[:1])
    np.testing.assert_array_equal(cloud.colors, [[0, 0, 0]])


def test_kinect_only_enables_verified_pinhole(monkeypatch) -> None:
    monkeypatch.setattr(kinect_source, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(kinect_source.subprocess, "Popen", lambda *args, **kwargs: None)
    settings = dict(depth_intrinsic=dict(width=640, height=480, fx=571.26, fy=571.26, cx=320, cy=240))
    assert KinectSource(settings).intrinsic is None
    assert KinectSource({**settings, "depth_intrinsic_verified": True}).intrinsic is not None
    with pytest.raises(ValueError, match="verificados"):
        KinectSource({**settings, "color_registration": {}})


def test_calibrated_capture_replay_and_sweep_copy(tmp_path) -> None:
    frame = frame_at(1000)
    frame.color_valid[0, 0] = False
    frame.xyz_m[0, 1, 0] = np.nan
    frame.xyz_m[0, 2, 1] = np.inf
    source = SimpleNamespace(read=lambda: frame, close=lambda: None)
    session = tmp_path / "session"
    assert capture(source, session, DEPTH, limit=1) == 1
    copied = tmp_path / "copied"
    copy_session([session], copied)
    restored = ReplaySource(copied).read()
    assert restored.intrinsic is None
    np.testing.assert_array_equal(restored.xyz_m, frame.xyz_m)
    np.testing.assert_array_equal(restored.color_valid, frame.color_valid)
    assert len(project(restored, DEPTH).points) == frame.mm.size - 3
    report = dict(reconstruction=dict(camera_to_global=[np.eye(4).tolist()]), parameters=dict(depth=DEPTH))
    assert build_cloud(copied, report, 0.015).has_points()
    report["reconstruction"]["camera_to_global"][0][0][0] = float("nan")
    with pytest.raises(ValueError, match="pose"):
        build_cloud(copied, report, 0.015)


def test_calibrated_frame_without_pinhole_uses_icp() -> None:
    frame = frame_at(1000)
    view = prepare(frame, DEPTH, 0.045, features=False)
    assert view.camera is view.rgbd is None
    settings = dict(voxel_m=0.045, icp_m=0.09, max_step_m=0.9, max_step_deg=45, color_weight=4)
    result = register_pair(view, view, settings, "rgbd", np.eye(4))
    assert result.fitness == pytest.approx(1)
    np.testing.assert_allclose(result.transformation, np.eye(4))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_rejects_nonfinite_pose_and_web_export(bad: float) -> None:
    pose = np.eye(4)
    pose[0, 3] = bad
    with pytest.raises(ValueError, match="pose"):
        finite_pose(pose)
    cloud = project(replace(frame_at(1000), color_valid=None), DEPTH)
    np.asarray(cloud.points)[0, 2] = bad
    with pytest.raises(ValueError, match="finitos"):
        specification(cloud)
