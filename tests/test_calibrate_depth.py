"""Pruebas del ajuste, verificación física y uso del pinhole guardado."""

from dataclasses import replace

import numpy as np
import pytest
import yaml

from src.calibrate_depth import calibrate, plane_gaps, write_verified
from src.model import Frame, Intrinsic
from src.reconstruct import points_at, project, rgbd_images


DEPTH = dict(min_mm=500, max_mm=4000, invalid_mm=[0])


@pytest.fixture
def calibration_data():
    camera = Intrinsic(64, 48, 72, 80, 30, 23)
    u, v = np.meshgrid(np.arange(camera.width), np.arange(camera.height))
    mm = np.full(u.shape, 2000, np.uint16)
    xyz = camera.unproject(u, v, mm / 1000).astype(np.float32)
    frame = Frame(np.zeros_like(xyz, dtype=np.uint8), mm, None, "", "kinect_v1_sdk_1_8",
                  {"xyz": "MapDepthFrameToSkeletonFrame"}, xyz, np.ones_like(mm, dtype=bool))
    references = [
        {"frame": 1, "depth_uv": [[12, 12], [30, 12]], "rgb_uv": [[13, 12], [31, 12]], "length_mm": 500},
        {"frame": 2, "depth_uv": [[48, 12], [48, 32]], "rgb_uv": [[48, 13], [48, 33]], "length_mm": 500},
    ]
    return [frame, frame, frame], references, camera


def test_fit_validates_heldout_scale_and_color_and_writes_verified_yaml(calibration_data, tmp_path):
    frames, references, camera = calibration_data
    report = calibrate(frames, references, DEPTH, 1, 2, 3)
    assert report["verified"]
    assert [view["frame"] for view in report["views"]] == [1, 2]
    assert report["heldout_p95_px"] < 1e-5
    assert report["intrinsic"]["fx"] == pytest.approx(camera.fx)
    assert report["intrinsic"]["fy"] == pytest.approx(camera.fy)
    assert report["references"][0]["pinhole_mm"] == pytest.approx(500)
    assert report["references"][0]["registered_rgb_offset_px"] == [1, 1]
    base = tmp_path / "config.yaml"
    original = {"paths": {"raw": "data/raw"}, "capture": {"average": 5}}
    base.write_text(yaml.safe_dump(original), encoding="utf-8")
    destination = tmp_path / "kinect.yaml"
    write_verified(base, destination, tmp_path / "tablero", report)
    saved = yaml.safe_load(destination.read_text(encoding="utf-8"))
    assert saved["paths"] == original["paths"]
    capture = saved["capture"]
    assert capture["depth_intrinsic_verified"]
    assert capture["depth_intrinsic"] == report["intrinsic"]
    assert capture["depth_intrinsic_validation"]["session"] == "tablero"
    with pytest.raises(FileExistsError):
        write_verified(base, destination, tmp_path / "tablero", report)
    assert yaml.safe_load(base.read_text(encoding="utf-8")) == original


@pytest.mark.parametrize(("field", "value"), [("length_mm", 600), ("rgb_uv", [[25, 12], [40, 12]])])
def test_bad_physical_reference_cannot_write_verified_yaml(calibration_data, tmp_path, field, value):
    frames, references, _ = calibration_data
    references[0][field] = value
    report = calibrate(frames, references, DEPTH, 1, 2, 3)
    assert not report["verified"]
    output = tmp_path / "verified.yaml"
    with pytest.raises(ValueError, match="validación no pasó"):
        write_verified(tmp_path / "config.yaml", output, tmp_path / "tablero", report)
    assert not output.exists()


def test_legacy_frames_cannot_be_used_to_fit_sdk_pinhole(calibration_data):
    frames, references, camera = calibration_data
    frames[0] = replace(frames[0], xyz_m=None, intrinsic=camera)
    with pytest.raises(ValueError, match="XYZ oficiales"):
        calibrate(frames, references, DEPTH, 1, 2, 3)


def test_calibrated_projection_and_rgbd_use_same_grid_and_mask(calibration_data):
    frames, _, camera = calibration_data
    frame = replace(frames[0], intrinsic=replace(camera, fx=70))
    frame.color_valid[0, 0] = False
    cloud = project(frame, DEPTH)
    assert len(cloud.points) == frame.mm.size - 1
    u, v = np.array([1]), np.array([0])
    expected = frame.intrinsic.unproject(u, v, np.array([2]))
    np.testing.assert_allclose(points_at(frame, v, u), expected)
    np.testing.assert_allclose(np.asarray(cloud.points)[:1], expected)
    assert not np.allclose(frame.xyz_m[v, u], expected)
    rgbd = rgbd_images(frame, DEPTH)
    assert np.asarray(rgbd.depth)[0, 0] == 0
    assert np.asarray(rgbd.depth)[0, 1] == 2


def test_historical_plane_gap_measures_known_layer_separation():
    y, x = np.meshgrid(np.arange(0.01, 0.59, 0.02), np.arange(0.01, 0.59, 0.02))
    plane = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    result = plane_gaps([plane, plane + [0, 0, 0.035]], np.array([0, 0, 1, 0]))
    assert result[0]["shared_cells"] >= 10
    assert result[0]["median_gap_mm"] == pytest.approx(35)
