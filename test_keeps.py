#
# PartCAD, 2026
#
# Licensed under Apache License, Version 2.0.
#
"""What a run keeps for 'pc qual sim export': the scene MuJoCo was started with.

A run leaves its record in its own directory, which the scene was exported into:
'simulate_mujoco.keep' lists what is there as 'mjcf' -- the model, what it refers
to beside it (read from the model, wherever the export put the meshes) and the
sidecar of PartCAD's names -- through PartCAD's record writer, and the
declaration says the same, so an export knows it before anything runs. Not the
recording: a view for a person, not data for the next tool.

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


def _a_run(directory, meshes="scene_meshes", compiler="", sidecar=True):
    """A run's directory as PartCAD and this package leave it: the scene, its meshes and names, pictures, a video."""
    scene = directory / "scene.xml"
    asset = ""
    if meshes:
        folder = directory / (meshes if not compiler else "assets")
        (folder / "parts").mkdir(parents=True) if compiler else folder.mkdir(parents=True)
        target = (folder / "parts" / "block.stl") if compiler else (folder / "block.stl")
        target.write_bytes(b"solid block\nendsolid block\n")
        asset = '<asset><mesh name="block" file="%s" /></asset>' % (
            "parts/block.stl" if compiler else meshes + "/block.stl"
        )
    scene.write_text('<?xml version="1.0" ?>\n<mujoco model="block">%s%s</mujoco>\n' % (compiler, asset))
    if sidecar:
        (directory / "scene.xml.names.json").write_text('{"format": "mjcf"}\n')
    (directory / "run.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    (directory / "before.png").write_bytes(b"\x89PNG")
    return str(scene)


@NEEDS_RECORDS
def test_a_run_keeps_its_scene_whole_and_nothing_else(tmp_path):
    scene = _a_run(tmp_path)

    kept = simulate_mujoco.keep({"record": str(tmp_path)}, scene)

    assert kept == ["mjcf"]
    manifest = json.loads((tmp_path / "record.json").read_text())
    # Listed where they are: the run's directory is the record, and nothing is copied.
    assert manifest["kept"] == {"mjcf": ["scene.xml", "scene_meshes", "scene.xml.names.json"]}
    assert sorted(os.listdir(tmp_path)) == sorted(
        ["scene.xml", "scene_meshes", "scene.xml.names.json", "run.mp4", "before.png", "record.json"]
    )


@NEEDS_RECORDS
def test_the_meshes_are_kept_where_the_export_put_them(tmp_path):
    """A package that re-tunes the export for its scenes is read above this one, and its 'mesh_dir' reaches the run."""
    scene = _a_run(tmp_path, meshes="assets")

    simulate_mujoco.keep({"record": str(tmp_path)}, scene)

    assert json.loads((tmp_path / "record.json").read_text())["kept"] == {
        "mjcf": ["scene.xml", "assets", "scene.xml.names.json"]
    }


@NEEDS_RECORDS
def test_a_compiler_s_mesh_directory_is_where_the_meshes_are(tmp_path):
    """MJCF's own way to say it: a mesh's 'file' under '<compiler meshdir=...>'."""
    scene = _a_run(tmp_path, compiler='<compiler meshdir="assets" />')

    simulate_mujoco.keep({"record": str(tmp_path)}, scene)

    assert json.loads((tmp_path / "record.json").read_text())["kept"]["mjcf"] == [
        "scene.xml",
        "assets",
        "scene.xml.names.json",
    ]


def test_what_a_scene_refers_to_is_read_from_it(tmp_path):
    """Each entry beside the model a 'file' reaches, once, in order; nothing outside the model's directory."""
    scene = tmp_path / "scene.xml"
    scene.write_text(
        '<mujoco><compiler assetdir="a" texturedir="t" />'
        '<asset><mesh file="m/one.stl" /><mesh file="m/two.stl" /><texture file="sky.png" />'
        '<hfield file="ground.png" /><mesh file="../../outside.stl" /><mesh file="/abs/olute.stl" /></asset>'
        '<include file="more.xml" /></mujoco>'
    )

    assert simulate_mujoco.referenced(str(scene)) == ["a", "t", "more.xml"]


@NEEDS_RECORDS
def test_a_scene_with_nothing_beside_it_keeps_the_model_alone(tmp_path):
    scene = _a_run(tmp_path, meshes=None, sidecar=False)

    assert simulate_mujoco.keep({"record": str(tmp_path)}, scene) == ["mjcf"]
    assert json.loads((tmp_path / "record.json").read_text())["kept"] == {"mjcf": ["scene.xml"]}


@NEEDS_RECORDS
def test_without_a_record_nothing_is_kept(tmp_path):
    """Run outside PartCAD, or by one that asked for no record: nothing is written."""
    scene = _a_run(tmp_path)

    assert simulate_mujoco.keep({}, scene) == []
    assert not (tmp_path / "record.json").exists()


def test_what_a_run_keeps_is_what_partcad_yaml_declares():
    declared = yaml.safe_load(open(os.path.join(HERE, "partcad.yaml")))
    assert sorted(declared["simulation"]["mujoco"]["keeps"]) == ["mjcf"]
    assert declared["partcad"] == ">=0.10.86"
