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
    assert manifest["kept"] == {"mjcf": ["scene.xml", "scene_meshes/block.stl", "scene.xml.names.json"]}
    assert sorted(os.listdir(tmp_path)) == sorted(
        ["scene.xml", "scene_meshes", "scene.xml.names.json", "run.mp4", "before.png", "record.json"]
    )


@NEEDS_RECORDS
def test_the_meshes_are_kept_where_the_export_put_them(tmp_path):
    """A package that re-tunes the export for its scenes is read above this one, and its 'mesh_dir' reaches the run."""
    scene = _a_run(tmp_path, meshes="assets")

    simulate_mujoco.keep({"record": str(tmp_path)}, scene)

    assert json.loads((tmp_path / "record.json").read_text())["kept"] == {
        "mjcf": ["scene.xml", "assets/block.stl", "scene.xml.names.json"]
    }


@NEEDS_RECORDS
def test_a_compiler_s_mesh_directory_is_where_the_meshes_are(tmp_path):
    """MJCF's own way to say it: a mesh's 'file' under '<compiler meshdir=...>'."""
    scene = _a_run(tmp_path, compiler='<compiler meshdir="assets" />')

    simulate_mujoco.keep({"record": str(tmp_path)}, scene)

    assert json.loads((tmp_path / "record.json").read_text())["kept"]["mjcf"] == [
        "scene.xml",
        "assets/parts/block.stl",
        "scene.xml.names.json",
    ]


def test_what_a_scene_refers_to_is_read_from_it(tmp_path):
    """Each file beside the model it reads, by its own path, once, in order; nothing outside the model's directory."""
    scene = tmp_path / "scene.xml"
    scene.write_text(
        '<mujoco><compiler assetdir="a" texturedir="t" />'
        '<asset><mesh file="m/one.stl" /><mesh file="m/two.stl" /><texture file="sky.png" />'
        '<hfield file="ground.png" /><mesh file="../../outside.stl" /><mesh file="/abs/olute.stl" /></asset>'
        '<include file="more.xml" /></mujoco>'
    )

    assert simulate_mujoco.referenced(str(scene)) == [
        os.path.join("a", "m", "one.stl"),
        os.path.join("a", "m", "two.stl"),
        os.path.join("t", "sky.png"),
        os.path.join("a", "ground.png"),
        "more.xml",
    ]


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


def test_partcad_floor_is_one_lower_bound_set_when_partcad_s_change_is_released():
    """The release with what this needs is the one PartCAD's change is merged as, and is set then, as the last step.

    Until then the floor is one a checkout of that change satisfies, and no
    number here pins it: a number in a test is one more place to forget.
    """
    import re

    with open(os.path.join(HERE, "partcad.yaml"), encoding="utf-8") as f:
        text = f.read()
    assert re.fullmatch(r">=\d+\.\d+\.\d+", yaml.safe_load(text)["partcad"])
    said = " ".join(line.lstrip("# ") for line in text[: text.index("\npartcad:")].splitlines()[-8:])
    assert "set when PartCAD's change is released" in " ".join(said.split())


# --- S4 of the review: the files the model reads, and nothing else ----------------------


def _kept(directory):
    return json.loads((directory / "record.json").read_text())["kept"]["mjcf"]


@NEEDS_RECORDS
def test_only_the_files_the_model_references_are_kept_not_the_directories_they_are_in(tmp_path):
    """(a) 'meshdir="assets/m"' with one mesh handed out 302 files, 300 of them unrelated ones under 'assets/other'."""
    (tmp_path / "assets" / "m").mkdir(parents=True)
    (tmp_path / "assets" / "m" / "block.stl").write_bytes(b"solid block\nendsolid block\n")
    (tmp_path / "assets" / "m" / "unused.stl").write_bytes(b"solid unused\nendsolid unused\n")
    (tmp_path / "assets" / "other").mkdir()
    for index in range(300):
        (tmp_path / "assets" / "other" / ("%d.stl" % index)).write_bytes(b"solid x\nendsolid x\n")
    scene = tmp_path / "scene.xml"
    scene.write_text('<mujoco><compiler meshdir="assets/m"/><asset><mesh name="b" file="block.stl"/></asset></mujoco>')

    simulate_mujoco.keep({"record": str(tmp_path)}, str(scene))

    assert _kept(tmp_path) == ["scene.xml", "assets/m/block.stl"]


@NEEDS_RECORDS
@pytest.mark.skipif(not hasattr(os, "symlink") or os.name == "nt", reason="symbolic links")
@pytest.mark.parametrize("where", ["the file", "a directory on the way"])
def test_a_referenced_file_reached_through_a_link_is_skipped_and_said_not_raised_after_the_run(tmp_path, where):
    """(b) a link raised "A link is not kept" from 'keep()' after the run had happened."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "block.stl").write_bytes(b"solid block\nendsolid block\n")
    run = tmp_path / "run"
    run.mkdir()
    if where == "the file":
        (run / "meshes").mkdir()
        os.symlink(elsewhere / "block.stl", run / "meshes" / "block.stl")
    else:
        os.symlink(elsewhere, run / "meshes")
    (run / "ok.stl").write_bytes(b"solid ok\nendsolid ok\n")
    scene = run / "scene.xml"
    scene.write_text(
        '<mujoco><asset><mesh name="b" file="meshes/block.stl"/><mesh name="o" file="ok.stl"/></asset></mujoco>'
    )
    said = []

    assert simulate_mujoco.keep({"record": str(run)}, str(scene), said) == ["mjcf"]

    assert _kept(run) == ["scene.xml", "ok.stl"]
    (warning,) = said
    assert "'meshes/block.stl' is not kept" in warning and "is a link" in warning


def test_every_compiler_is_read_and_a_later_one_s_attribute_wins(tmp_path):
    """(c) only the first '<compiler>' was read; MuJoCo merges them all."""
    scene = tmp_path / "scene.xml"
    scene.write_text(
        '<mujoco><compiler meshdir="old" texturedir="tex"/><compiler angle="radian"/><compiler meshdir="new"/>'
        '<asset><mesh file="a.stl"/><texture file="b.png"/></asset></mujoco>'
    )

    assert simulate_mujoco.referenced(str(scene)) == [os.path.join("new", "a.stl"), os.path.join("tex", "b.png")]


def test_only_the_attributes_mujoco_reads_a_file_from_on_the_elements_it_reads_them_on(tmp_path):
    """(d) 'file' was read on any element - '<body file="run.mp4"/>' kept the recording - and a cube's faces missed."""
    scene = tmp_path / "scene.xml"
    scene.write_text(
        '<mujoco><worldbody><body file="run.mp4"/><geom file="nope.stl"/></worldbody>'
        '<asset><texture type="cube" fileright="r.png" fileleft="l.png" fileup="u.png" filedown="d.png"'
        ' filefront="f.png" fileback="b.png"/><skin file="skin.skn"/><hfield file="h.png"/></asset></mujoco>'
    )

    assert simulate_mujoco.referenced(str(scene)) == [
        "r.png",
        "l.png",
        "u.png",
        "d.png",
        "f.png",
        "b.png",
        "skin.skn",
        "h.png",
    ]


def test_an_included_file_is_kept_and_what_it_refers_to_too(tmp_path):
    """An '<include>' is part of the model: followed, under the merged '<compiler>', each file once."""
    (tmp_path / "parts.xml").write_text('<mujoco><asset><mesh file="leg.stl"/></asset></mujoco>')
    scene = tmp_path / "scene.xml"
    scene.write_text('<mujoco><compiler meshdir="m"/><include file="parts.xml"/><include file="parts.xml"/></mujoco>')

    assert simulate_mujoco.referenced(str(scene)) == ["parts.xml", os.path.join("m", "leg.stl")]
