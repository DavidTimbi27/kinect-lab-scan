"""Pruebas del barrido, cierre manual y reconstrucción jerárquica."""

from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import open3d as o3d
import pytest

from src.model import load_config
from src import scan_estaciones
from src.scan_estaciones import ScanOptions, capture_stations, fit_station_graph, reconstruct_stations, rotation
from src.sources.kinect_source import KinectSource
from src.sources.synthetic_source import SyntheticSource
from src.web_viewer import export_web


class FakeStations:
    """Emite un lote controlado y registra las solicitudes del operador."""

    def __init__(self, options, *, offset=0):
        self.options = options
        self.offset = offset
        self.station = -1
        self.events = []
        self.frame = SyntheticSource(1).read()

    def begin_station(self):
        self.station += 1
        self.index = 0
        self.events.append(("begin", self.station))

    def read(self):
        tilt = self.options.tilts[self.index // self.options.pairs]
        self.index += 1
        self.events.append(("read", self.station, tilt))
        return replace(self.frame, calibration={**self.frame.calibration,
                       "tilt_requested_deg": tilt, "tilt_actual_deg": tilt + self.offset})

    def close(self):
        self.events.append(("close", self.station))


def config():
    return load_config(Path(__file__).resolve().parents[1] / "config.yaml")


def test_manual_turn_close_and_persistent_manifest(tmp_path, caplog):
    options = ScanOptions(15, (-15, 0, 15), 5, 3)
    source = FakeStations(options, offset=3)
    answers = iter(["", "cerrar", ""])
    prompts = []

    def prompt(message):
        prompts.append(message)
        return next(answers)

    raw = tmp_path / "scan"
    capture_stations(source, raw, config()["depth"], options, prompt)
    assert source.events.count(("read", 0, -15)) == 5
    assert source.events[-1] == ("close", 2)
    frames = json.loads((raw / "metadata.json").read_text(encoding="utf-8"))["frames"]
    assert [f["yaw_nominal_deg"] for f in frames[::3]] == [0, 15, 0]
    assert [f["station_index"] for f in frames[::3]] == [0, 1, 2]
    assert [f["tilt_requested_deg"] for f in frames[:3]] == [-15, 0, 15]
    assert frames[-1]["closure_station"] and frames[-1]["tilt_actual_deg"] == 18
    assert all(f["timestamp"] and f["intrinsic"] and f["averaged_frames"] == 5 for f in frames)
    assert "Estación 0 completada. Gira el sensor 15° (sentido antihorario)" in prompts[0]
    assert "Vuelve a la posición" in prompts[2]
    assert "tilt solicitado" in caplog.text


def test_motor_and_camera_coordinate_conventions():
    with pytest.raises(ValueError, match="preposicionar"):
        ScanOptions(15, (-27, 0), 5, 3)
    forward = [0, 0, 1]
    assert (rotation("x", 15)[:3, :3] @ forward)[1] < 0
    assert (rotation("y", -15)[:3, :3] @ forward)[0] < 0


def test_station_protocol_reports_actual_angle_separately():
    n = 640 * 480
    payload = bytes(n*22) + np.array([-15, -12], dtype="<i4").tobytes()
    source = KinectSource.__new__(KinectSource)
    source.process = SimpleNamespace(stdin=BytesIO(), stdout=BytesIO(payload))
    source.stations, source.sweep, source.override, source.intrinsic = True, False, None, None
    source.begin_station()
    frame = source.read()
    assert source.process.stdin.getvalue() == b"station\n"
    assert frame.calibration["tilt_requested_deg"] == -15
    assert frame.calibration["tilt_actual_deg"] == -12


def test_station_replay_produces_tsdf_audit_and_web(tmp_path):
    settings = config()
    settings["tsdf"].update(voxel_length=0.02, sdf_trunc=0.08)
    session, output = tmp_path / "scan", tmp_path / "out"
    options = ScanOptions(5, (-2, 0, 2), 1, 0)
    decisions = iter(["", "cerrar", ""])
    capture_stations(FakeStations(options), session, settings["depth"], options, lambda _: next(decisions))
    report = reconstruct_stations(session, output, settings)
    scan = report["station_scan"]
    assert scan["intrinsics_status"] == "verificados"
    assert scan["component_count"] == 1
    assert scan["closure"]["connected"] and scan["closure"]["rotation_deg"] < 2
    assert scan["neighbors"][0]["samples"] > 100
    assert scan["reserved_plane"]["samples"] > 100
    assert report["reconstruction"]["captures"] == 9
    edges = json.loads((output / "registro_pares.json").read_text(encoding="utf-8"))
    assert len([row for row in edges if row["level"] == "tilt"]) == 9
    assert len([row for row in edges if row["level"] == "station"]) == 3
    assert all("reason" in edge for edge in edges)
    assert (output / "malla_tsdf.ply").stat().st_size > 0
    assert export_web(session, output).stat().st_size > 0


def test_failed_yaw_seed_uses_neighbor_fpfh_and_marks_nominal_departure(monkeypatch):
    random = np.random.default_rng(9)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(random.normal(0, 0.1, (300, 3))))
    cloud.estimate_normals()
    settings = config()
    calls = []

    def rescue(source, target, registration, method, prior):
        assert source.feature is not None and target.feature is not None
        calls.append(method)
        return SimpleNamespace(transformation=np.eye(4))

    monkeypatch.setattr(scan_estaciones, "register_pair", rescue)
    seed = np.eye(4)
    seed[0, 3] = 2
    graph, edges = fit_station_graph([cloud, cloud], [np.eye(4), seed], settings["registration"],
                                     {(0, 1)}, settings["stations"], fallback=True)
    assert calls == ["fpfh"]
    assert len(graph.edges) == 1
    assert edges[0]["initial_attempt"]["reason"] == "solapamiento_inicial_insuficiente"
    assert edges[0]["fallback"]["method"] == "fpfh_ransac"
    assert edges[0]["accepted"] and edges[0]["exceeds_nominal_threshold"]
