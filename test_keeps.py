#
# PartCAD, 2026
#
# Licensed under Apache License, Version 2.0.
#
"""What a run keeps for 'pc qual sim export': the scene MuJoCo was started with, and the recording.

A run leaves its record in its own directory, which the scene was exported into:
'simulate_mujoco.keep' lists what is there by type ('mjcf': the model, its meshes
and the sidecar of PartCAD's names; 'video': the recording) through PartCAD's
record writer, and the declaration says the same types, so an export knows
them before anything runs.

Needs PartCAD with its record writer ('record', in its wrappers); no MuJoCo.
"""

import json
import os
import sys

import pytest
import yaml

import partcad as pc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append(os.path.join(os.path.dirname(pc.__file__), "wrappers"))

import simulate_mujoco  # noqa: E402

try:
    import record  # noqa: F401,E402

    HAS_RECORDS = True
except ImportError:
    HAS_RECORDS = False
NEEDS_RECORDS = pytest.mark.skipif(not HAS_RECORDS, reason="this PartCAD has no record writer (stage 3 of its records)")


def _a_run(directory, meshes=True, sidecar=True, video=True):
    """A run's directory as PartCAD and this package leave it: the scene, its files, the pictures, the video."""
    scene = directory / "scene.xml"
    scene.write_text('<?xml version="1.0" ?>\n<mujoco model="block"/>\n')
    if meshes:
        (directory / "scene_meshes").mkdir()
        (directory / "scene_meshes" / "block.stl").write_bytes(b"solid block\nendsolid block\n")
    if sidecar:
        (directory / "scene.xml.names.json").write_text('{"format": "mjcf"}\n')
    if video:
        (directory / "run.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    (directory / "before.png").write_bytes(b"\x89PNG")
    return str(scene)


@NEEDS_RECORDS
def test_a_run_keeps_its_scene_whole_and_its_recording(tmp_path):
    scene = _a_run(tmp_path)

    kept = simulate_mujoco.keep({"record": str(tmp_path)}, scene, str(tmp_path), "run.mp4")

    assert kept == ["mjcf", "video"]
    manifest = json.loads((tmp_path / "record.json").read_text())
    # Listed where they are: the run's directory is the record, and nothing is copied.
    assert manifest["kept"] == {"mjcf": ["scene.xml", "scene_meshes", "scene.xml.names.json"], "video": ["run.mp4"]}
    assert sorted(os.listdir(tmp_path)) == sorted(
        ["scene.xml", "scene_meshes", "scene.xml.names.json", "run.mp4", "before.png", "record.json"]
    )


@NEEDS_RECORDS
def test_a_scene_with_nothing_beside_it_keeps_the_model_alone(tmp_path):
    scene = _a_run(tmp_path, meshes=False, sidecar=False, video=False)

    assert simulate_mujoco.keep({"record": str(tmp_path)}, scene, str(tmp_path), None) == ["mjcf"]
    assert json.loads((tmp_path / "record.json").read_text())["kept"] == {"mjcf": ["scene.xml"]}


@NEEDS_RECORDS
def test_without_a_record_nothing_is_kept(tmp_path):
    """Run outside PartCAD, or by one that asked for no record: nothing is written."""
    scene = _a_run(tmp_path)

    assert simulate_mujoco.keep({}, scene, str(tmp_path), "run.mp4") == []
    assert not (tmp_path / "record.json").exists()


def test_what_a_run_keeps_is_what_partcad_yaml_declares():
    declared = yaml.safe_load(open(os.path.join(HERE, "partcad.yaml")))
    assert sorted(declared["simulation"]["mujoco"]["keeps"]) == ["mjcf", "video"]
    assert declared["partcad"] == ">=0.10.86"
